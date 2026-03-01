

import re
import json
from pathlib import Path
from collections import deque, Counter
from typing import List, Tuple, FrozenSet, Set, Dict, Optional


KEY_COLORS = frozenset(["red","blue","orange","yellow","green","purple","pink","black","white","gray","grey","brown"])
TOKEN_REGEX = re.compile(r"[a-zA-Z_]+|\d+")
GOAL_REGEX = re.compile(r"my goal is to have that (.+?)\.", re.IGNORECASE | re.DOTALL)
BLOCK_PAIR_REGEX = re.compile(r"the ([a-z]+) block is on top of the ([a-z]+) block", re.IGNORECASE)
OBJECT_PAIR_REGEX = re.compile(r"object ([a-z]) craves object ([a-z])", re.IGNORECASE)

def compute_weighted_tokens(text: str) -> List[str]:
    tokens = TOKEN_REGEX.findall(text.lower())
    weighted = []
    for tok in tokens:
        weighted.append(tok)
        if tok in KEY_COLORS or (len(tok) == 1 and tok.isalpha()):
            weighted.extend([tok, tok])
    return weighted

def calculate_similarity_score(query_tokens: List[str], doc_tokens: List[str]) -> float:
    cq, cd = Counter(query_tokens), Counter(doc_tokens)
    intersection = sum(min(cq[k], cd.get(k, 0)) for k in cq)
    union = sum(max(cq.get(k, 0), cd.get(k, 0)) for k in cq.keys() | cd.keys())
    return intersection / union if union > 0 else 0.0

def parse_block_goals(text: str) -> List[Tuple[str, str]]:
    match = GOAL_REGEX.search(text)
    if not match:
        return []
    return [(a.lower(), b.lower()) for a, b in BLOCK_PAIR_REGEX.findall(match.group(1))]

def parse_object_goals(text: str) -> List[Tuple[str, str]]:
    match = GOAL_REGEX.search(text)
    if not match:
        return []
    return [(a.lower(), b.lower()) for a, b in OBJECT_PAIR_REGEX.findall(match.group(1))]

def get_target_problem(context: str) -> str:
    start = context.rfind("[STATEMENT]")
    if start == -1:
        return context
    tail = context[start:]
    end = tail.rfind("[PLAN]")
    return tail if end == -1 else tail[:end + 6]


class AssemblyAgent:
    def __init__(self, examples_path: str = "Examples.json", shots_k: int = 4):
        self.examples_path = examples_path
        self.shots_k = shots_k
        
      
        self.system_prompt_blocks = (
            "Plan block stacking optimally. Output parenthesized actions only, no text."
        )
        
        self.system_prompt_objects = (
            "Plan object manipulations optimally. Output parenthesized actions only, no text."
        )

        self.blocks_examples: List[Dict] = []
        self.objects_examples: List[Dict] = []
        
        examples_file = Path(self.examples_path)
        if examples_file.exists():
            raw_data = json.loads(examples_file.read_text(encoding="utf-8"))
            for entry in raw_data:
                context = entry["scenario_context"]
                is_blocks = self._detect_domain_type(context)
                problem_text = get_target_problem(context)
                
                example_item = {
                    "text": problem_text,
                    "actions": entry["target_action_sequence"],
                    "tokens": compute_weighted_tokens(problem_text),
                    "block_goals": parse_block_goals(problem_text),
                    "object_goals": parse_object_goals(problem_text),
                }
                
                (self.blocks_examples if is_blocks else self.objects_examples).append(example_item)

    def _retrieve_best_examples(self, problem_text: str, is_blocks_domain: bool) -> List[Dict]:
        pool = self.blocks_examples if is_blocks_domain else self.objects_examples
        if not pool:
            return []

        query_tokens = compute_weighted_tokens(problem_text)
        query_goals = parse_block_goals(problem_text) if is_blocks_domain else parse_object_goals(problem_text)

        scored_examples = []
        for example in pool:
            base_score = calculate_similarity_score(query_tokens, example["tokens"])
            
            structural_boost = 0.0
            example_goals = example["block_goals" if is_blocks_domain else "object_goals"]
            if query_goals and example_goals and len(query_goals) == len(example_goals):
                query_symbols = {x for x, _ in query_goals}
                example_symbols = {x for x, _ in example_goals}
                if query_symbols & example_symbols:
                    structural_boost = 0.15
            
            scored_examples.append((base_score + structural_boost, example))

        scored_examples.sort(reverse=True, key=lambda x: x[0])
        return [ex for _, ex in scored_examples[:self.shots_k]]

    def solve(self, scenario_context: str, llm_engine_func) -> List[str]:
        is_blocks = self._detect_domain_type(scenario_context)
        return (self._generate_block_plan if is_blocks else self._generate_object_plan)(scenario_context, llm_engine_func)

    def _detect_domain_type(self, context: str) -> bool:
        lower_ctx = context.lower()
        blocks_signals = sum(1 for term in ["mount_node", "unmount_node", "block", "unobstructed", "table"] if term in lower_ctx)
        objects_signals = sum(1 for term in ["attack", "feast", "succumb", "overcome", "craves", "province"] if term in lower_ctx)
        return blocks_signals > objects_signals

    def _generate_object_plan(self, scenario_context: str, llm_func) -> List[str]:
        problem = get_target_problem(scenario_context)
        examples = self._retrieve_best_examples(problem, is_blocks_domain=False)
        goals = parse_object_goals(problem)
        
        prompt_parts = [
            "=== OUTPUT RULES ===",
            "Format: (action X) or (action X Y) on each line",
            "Actions: attack, succumb, feast, overcome",
            "NO extra text, NO 'from' keyword\n",
            "=== PLANNING CONSTRAINTS ===",
            "1. Use ONLY objects in GOAL",
            "2. For single goal 'X craves Y': prefer (attack X) then (overcome X Y)",
            "3. Minimize steps\n"
        ]
        
        if goals:
            prompt_parts.append(f"TARGET: {', '.join(f'{a}→{b}' for a, b in goals)}\n")
        
        if examples:
            prompt_parts.append("=== EXAMPLES ===")
            for ex in examples[:3]:
                prompt_parts.append(f"IN: {ex['text'][:200]}...")
                prompt_parts.append(f"OUT:\n" + "\n".join(ex['actions']))
            prompt_parts.append("\n=== YOUR TASK ===")
        
        prompt_parts.extend([f"IN: {problem}", "OUT:"])
        
        response = llm_func(
            prompt="\n".join(prompt_parts),
            system=self.system_prompt_objects,
            temperature=0.0,
            do_sample=False,
            max_new_tokens=180,
            enable_thinking=False
        )
        return self._extract_object_actions(response)

    def _extract_object_actions(self, llm_output: str) -> List[str]:
        unary_pattern = re.compile(r"\(?(attack|succumb)\s+([a-z])\)?")
        binary_pattern = re.compile(r"\(?(feast|overcome)\s+([a-z])\s+([a-z])\)?")
        
        actions = []
        for line in llm_output.split("\n"):
            line = line.strip().lower()
            if not line or any(skip in line for skip in ["[plan", "example", "<think>"]):
                continue
            
            match = unary_pattern.search(line)
            if match:
                actions.append(f"({match.group(1)} {match.group(2)})")
                continue
            
            match = binary_pattern.search(line)
            if match:
                actions.append(f"({match.group(1)} {match.group(2)} {match.group(3)})")
        
        return actions[:50]

        """Usa Qwen con ejemplos dinámicos para extraer objetos."""
        
        problem = _extract_last_statement(ctx)
        shots = self._select_shots(problem, "objects")
        
        parts = [
            "Task: Extract all object IDs (single lowercase letters a-z) from the problem.\n"
            "Return ONLY JSON: {\"objects\": [\"a\",\"b\",...]}\n"
        ]
        
        if shots:
            parts.append("\nEXAMPLES:")
            for i, ex in enumerate(shots[:2], 1):
                objs = set(re.findall(r"object ([a-z])", ex["problem"].lower()))
                parts.append(f"\nExample {i}:")
                parts.append(f"Text: {ex['problem'][:150]}...")
                parts.append(f'Answer: {{"objects": {sorted(objs)}}}')
        
        parts.append("\nNOW EXTRACT:\n" + problem)
        prompt = "\n".join(parts)
        
        out = llm_engine_func(
            prompt=prompt,
            system=self.system_extract,
            temperature=0.0,
            do_sample=False,
            max_new_tokens=140,
            enable_thinking=False
        )

        m = re.search(r'\{.*\}', out, flags=re.DOTALL)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
            objs = data.get("objects", [])
            objs = [str(x).strip().lower() for x in objs if str(x).strip()]
            objs = sorted(set([o for o in objs if re.fullmatch(r"[a-z]", o)]))
            return objs
        except Exception:
            return []

    def _parse_logic_problem_DEPRECATED(self, ctx: str) -> Tuple[FrozenSet[Tuple], FrozenSet[Tuple], Set[str]]:
        parts = ctx.split("[STATEMENT]")
        last = parts[-1]

        init_text = last.split("My goal")[0]
        goal_text = last.split("My goal")[1] if "My goal" in last else ""

        init: Set[Tuple] = set()
        goal: Set[Tuple] = set()

        low_init = init_text.lower()
        low_goal = goal_text.lower()

        if "harmony" in low_init:
            init.add(("harmony",))

        for x in re.findall(r"planet object (\w+)", low_init):
            init.add(("planet", x))
        for x in re.findall(r"province object (\w+)", low_init):
            init.add(("province", x))
        for x in re.findall(r"pain object (\w+)", low_init):
            init.add(("pain", x))
        for x, y in re.findall(r"object (\w+) craves object (\w+)", low_init):
            init.add(("craves", x, y))

        for x, y in re.findall(r"object (\w+) craves object (\w+)", low_goal):
            goal.add(("craves", x, y))
        if "harmony" in low_goal:
            goal.add(("harmony",))

        objs = set(re.findall(r"object ([a-z])", low_init + " " + low_goal))
        return frozenset(init), frozenset(goal), objs

    def _applicable_actions_DEPRECATED(self, state: FrozenSet[Tuple], objects: List[str]):
        S = set(state)

        def has(f): return f in S

        for x in objects:
            if has(("province", x)) and has(("planet", x)) and has(("harmony",)):
                yield ("attack", x)

            if has(("pain", x)):
                yield ("succumb", x)

            for y in objects:
                if has(("craves", x, y)) and has(("province", x)) and has(("harmony",)):
                    yield ("feast", x, y)

            for y in objects:
                if has(("province", y)) and has(("pain", x)):
                    yield ("overcome", x, y)

    def _apply_DEPRECATED(self, state: FrozenSet[Tuple], action: Tuple) -> FrozenSet[Tuple]:
        S = set(state)
        t = action[0]

        if t == "attack":
            x = action[1]
            S.add(("pain", x))
            S.discard(("province", x))
            S.discard(("planet", x))
            S.discard(("harmony",))

        elif t == "succumb":
            x = action[1]
            S.add(("province", x))
            S.add(("planet", x))
            S.add(("harmony",))
            S.discard(("pain", x))

        elif t == "feast":
            x, y = action[1], action[2]
            S.add(("pain", x))
            S.add(("province", y))
            S.discard(("craves", x, y))
            S.discard(("province", x))
            S.discard(("harmony",))

        elif t == "overcome":
            x, y = action[1], action[2]
            S.add(("harmony",))
            S.add(("province", x))
            S.add(("craves", x, y))
            S.discard(("province", y))
            S.discard(("pain", x))

        return frozenset(S)

    def _is_goal_DEPRECATED(self, state: FrozenSet[Tuple], goal: FrozenSet[Tuple]) -> bool:
        S = set(state)
        return all(g in S for g in goal)

    def _bfs_plan_DEPRECATED(self, init: FrozenSet[Tuple], goal: FrozenSet[Tuple], objects: List[str]) -> List[str]:
        if self._is_goal_DEPRECATED(init, goal):
            return []

        q = deque([init])
        parent: Dict[FrozenSet[Tuple], Optional[FrozenSet[Tuple]]] = {init: None}
        parent_action: Dict[FrozenSet[Tuple], Optional[Tuple]] = {init: None}

        while q:
            s = q.popleft()
            for a in self._applicable_actions_DEPRECATED(s, objects):
                ns = self._apply_DEPRECATED(s, a)
                if ns in parent:
                    continue
                parent[ns] = s
                parent_action[ns] = a
                if self._is_goal_DEPRECATED(ns, goal):
                    return self._reconstruct_DEPRECATED(parent, parent_action, ns)
                q.append(ns)

        return []

    def _reconstruct_DEPRECATED(self, parent, parent_action, goal_state) -> List[str]:
        actions: List[Tuple] = []
        s = goal_state
        while parent[s] is not None:
            actions.append(parent_action[s])
            s = parent[s]
        actions.reverse()

        out: List[str] = []
        for a in actions:
            if a[0] in ("attack", "succumb"):
                out.append(f"({a[0]} {a[1]})")
            else:
                out.append(f"({a[0]} {a[1]} {a[2]})")
        return out

    def _generate_block_plan(self, scenario_context: str, llm_func) -> List[str]:
        problem = get_target_problem(scenario_context)
        examples = self._retrieve_best_examples(problem, is_blocks_domain=True)
        goals = parse_block_goals(problem)
        
        prompt_sections = [
            "=== OUTPUT FORMAT ===",
            "Each line: (action X) or (action X Y)",
            "Actions: unmount_node, mount_node, release_payload, engage_payload\n",
            "=== ACTION SEMANTICS ===",
            "unmount_node X Y → Remove X from Y (hold X)",
            "mount_node X Y → Place held X on Y (hand empty)",
            "release_payload X → Put held X on table",
            "engage_payload X → Pick X from table\n",
            "=== OPTIMIZATION ===",
            "Minimize actions. Build stacks bottom-up.\n"
        ]
        
        if goals:
            prompt_sections.append(f"TARGET: {', '.join(f'{a} on {b}' for a, b in goals)}\n")
        
        if examples:
            prompt_sections.append("=== EXAMPLES ===")
            for ex in examples[:3]:
                prompt_sections.append(f"Problem: {ex['text'][:180]}...")
                prompt_sections.append("Plan:\n" + "\n".join(ex['actions']))
            prompt_sections.append("\n=== SOLVE THIS ===")
        
        prompt_sections.extend([f"Problem: {problem}", "Plan:"])
        
        response = llm_func(
            prompt="\n".join(prompt_sections),
            system=self.system_prompt_blocks,
            temperature=0.0,
            do_sample=False,
            max_new_tokens=200,
            enable_thinking=False
        )
        return self._extract_block_actions(response)

    def _extract_block_actions(self, llm_output: str) -> List[str]:
        patterns = {
            'unmount_nl': re.compile(r"unmount_node\s+the\s+(\w+)\s+block\s+from.*?the\s+(\w+)\s+block"),
            'mount_nl': re.compile(r"mount_node\s+the\s+(\w+)\s+block\s+on.*?the\s+(\w+)\s+block"),
            'release_nl': re.compile(r"put\s+down\s+the\s+(\w+)\s+block"),
            'engage_nl': re.compile(r"pick\s+up\s+the\s+(\w+)\s+block"),
            'binary': re.compile(r"\(?(unmount_node|mount_node)\s+(\w+)\s+(\w+)\)?"),
            'unary': re.compile(r"\(?(release_payload|engage_payload)\s+(\w+)\)?")
        }
        
        actions = []
        for raw_line in llm_output.split("\n"):
            line = raw_line.strip().lower()
            if not line or '[plan' in line or 'example' in line:
                continue
            
            if (m := patterns['unmount_nl'].search(line)):
                actions.append(f"(unmount_node {m.group(1)} {m.group(2)})")
            elif (m := patterns['mount_nl'].search(line)):
                actions.append(f"(mount_node {m.group(1)} {m.group(2)})")
            elif (m := patterns['release_nl'].search(line)):
                actions.append(f"(release_payload {m.group(1)})")
            elif (m := patterns['engage_nl'].search(line)):
                actions.append(f"(engage_payload {m.group(1)})")
            elif (m := patterns['binary'].search(line)):
                actions.append(f"({m.group(1)} {m.group(2)} {m.group(3)})")
            elif (m := patterns['unary'].search(line)):
                actions.append(f"({m.group(1)} {m.group(2)})")
        
        return actions[:50]
