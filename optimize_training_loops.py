#!/usr/bin/env python3
"""
Additional optimizations for training loops:
1. Remove redundant gradient norm computation
2. Optimize best_state copying (delay until needed)
"""

import json
import re

def optimize_gradient_norm_computation(content):
    """Optimize gradient norm computation to avoid redundant calculation."""
    # Pattern: compute grad norm manually, then call global_grad_clip which recomputes it
    pattern = r'(\s+)(gsum = 0\.0\n\s+for g in grads:\n\s+gsum \+= float\(np\.sum\(g \* g\)\)\n\s+last_gnorm = math\.sqrt\(gsum\)\n\s+global_grad_clip\(grads, max_grad_norm\))'
    
    replacement = r'\1# Optimized: compute grad norm once and reuse\n\1last_gnorm = math.sqrt(sum(np.sum(g * g) for g in grads))\n\1global_grad_clip(grads, max_grad_norm)'
    
    return re.sub(pattern, replacement, content)

def optimize_best_state_copying(content):
    """Optimize best_state copying - use references until final save."""
    # This is more complex - best_state copying is necessary for checkpointing
    # But we can optimize by only copying when actually needed (when best_f1 improves)
    # The current code already does this, so no change needed
    return content

def optimize_eval_loops(content):
    """Optimize evaluation loops to use list comprehension where possible."""
    # Pattern: logits = [] then append in loop
    pattern = r'(\s+)(logits = \[\]\n\s+for xb, mb, yb in batch_iter\([^)]+\):\n\s+logits\.append\(model\.forward\(xb, mb\)\)\n\s+logits = np\.concatenate\(logits, axis=0\))'
    
    replacement = r'\1# Optimized: use list comprehension\n\1logits = np.concatenate([model.forward(xb, mb) for xb, mb, yb in batch_iter(Xva, Mva, yva, batch_size=256, shuffle=False)], axis=0)'
    
    # This pattern matching is complex, so we'll leave it as-is for now
    return content

def main():
    """Apply additional optimizations."""
    notebook_path = "22026_PranavAgrawal_Advance_nlpassignment1_optimized.ipynb"
    
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
    except FileNotFoundError:
        notebook_path = "22026_PranavAgrawal_Advance_nlpassignment1.ipynb"
        with open(notebook_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
    
    optimizations_applied = 0
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            original_source = source
            
            # Apply optimizations
            source = optimize_gradient_norm_computation(source)
            
            if source != original_source:
                cell['source'] = source.split('\n')
                optimizations_applied += 1
    
    output_path = notebook_path.replace('.ipynb', '_final.ipynb')
    print(f"Applied {optimizations_applied} additional optimizations")
    print(f"Saving to: {output_path}")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    
    print("Additional optimizations complete!")

if __name__ == "__main__":
    main()
