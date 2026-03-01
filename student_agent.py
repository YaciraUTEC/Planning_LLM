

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
            weighted.extend([tok, tok])  # Boost 3x total
    return weighted

def calculate_similarity_score(query_tokens: List[str], doc_tokens: List[str]) -> float:
    cq, cd = Counter(query_tokens), Counter(doc_tokens)
    intersection = sum(min(cq[k], cd.get(k, 0)) for k in cq)
    union = sum(max(cq.get(k, 0), cd.get(k, 0)) for k in cq.keys() | cd.keys())
    return intersection / union if union > 0 else 0.0

def parse_block_goals(text: str) -> List[Tuple[str, str]]:
    """Extrae pares (X, Y) donde 'X debe estar sobre Y' en bloques."""
    match = GOAL_REGEX.search(text)
    if not match:
        return []
    return [(a.lower(), b.lower()) for a, b in BLOCK_PAIR_REGEX.findall(match.group(1))]

def parse_object_goals(text: str) -> List[Tuple[str, str]]:
    """Extrae pares (X, Y) donde 'X crave Y' en objetos."""
    match = GOAL_REGEX.search(text)
    if not match:
        return []
    return [(a.lower(), b.lower()) for a, b in OBJECT_PAIR_REGEX.findall(match.group(1))]

def get_target_problem(context: str) -> str:
    """Extrae el último [STATEMENT]...[PLAN] bloque."""
    start = context.rfind("[STATEMENT]")
    if start == -1:
        return context
    tail = context[start:]
    end = tail.rfind("[PLAN]")
    return tail if end == -1 else tail[:end + 6]


class AssemblyAgent:
    def __init__(self, examples_path: str = "Examples.json", shots_k: int = 5):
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
        """Recupera top-k ejemplos más similares usando scoring híbrido."""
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
                    structural_boost = 0.15  # Boost mayor que c.py
            
            scored_examples.append((base_score + structural_boost, example))

        scored_examples.sort(reverse=True, key=lambda x: x[0])
        return [ex for _, ex in scored_examples[:self.shots_k]]

    def solve(self, scenario_context: str, llm_engine_func) -> List[str]:
        """Genera plan óptimo usando LLM + few-shot adaptativo."""
        is_blocks = self._detect_domain_type(scenario_context)
        return (self._generate_block_plan if is_blocks else self._generate_object_plan)(scenario_context, llm_engine_func)


    def _detect_domain_type(self, context: str) -> bool:
        """True si es dominio de bloques, False si es objetos."""
        lower_ctx = context.lower()
        blocks_signals = sum(1 for term in ["mount_node", "unmount_node", "block", "unobstructed", "table"] if term in lower_ctx)
        objects_signals = sum(1 for term in ["attack", "feast", "succumb", "overcome", "craves", "province"] if term in lower_ctx)
        return blocks_signals > objects_signals

    def _generate_object_plan(self, scenario_context: str, llm_func) -> List[str]:
        """Genera plan para dominio de objetos usando LLM + few-shot."""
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
        """Extrae acciones formales de objetos del output LLM."""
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

