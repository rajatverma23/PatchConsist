import traceback
from projects.models import ProjectLabel

def execute_rule_lf(lf, metadata):
    """
    Evaluates a rule-builder labeling function on image metadata.
    Rules structure: [{"field": "Region", "operator": "equals", "value": "South India"}]
    All rules must match (AND logic).
    """
    if not lf.rules:
        return None, 1.0, True  # Abstain if no rules
        
    for rule in lf.rules:
        field = rule.get('field')
        op = rule.get('operator')
        expected_val = str(rule.get('value', '')).strip().lower()
        
        # Get actual value from metadata
        actual_val = metadata.get(field)
        if actual_val is None:
            return None, 1.0, True  # Abstain if field not found
            
        actual_str = str(actual_val).strip().lower()
        
        if op == 'equals':
            if actual_str != expected_val:
                return None, 1.0, True
        elif op == 'contains':
            if expected_val not in actual_str:
                return None, 1.0, True
        elif op == 'in_range':
            try:
                # Expect expected_val to be min-max, e.g. "10-15"
                if '-' in expected_val:
                    min_str, max_str = expected_val.split('-')
                    min_val = float(min_str.strip())
                    max_val = float(max_str.strip())
                else:
                    min_val = max_val = float(expected_val)
                    
                actual_num = float(actual_val)
                if not (min_val <= actual_num <= max_val):
                    return None, 1.0, True
            except ValueError:
                return None, 1.0, True  # Cast failure -> abstain
        else:
            return None, 1.0, True  # Unknown operator -> abstain
            
    return lf.target_label, 1.0, False

def execute_python_lf(lf, metadata):
    """
    Executes a python code labeling function in a restricted sandbox.
    Expected return format: 
      - target_label name (string) OR None
      - OR tuple: (target_label_name, confidence)
    """
    code = lf.code
    
    # Restrict builtins to prevent filesystem or network access
    safe_builtins = {
        'abs': abs, 'all': all, 'any': any, 'bin': bin, 'bool': bool, 'chr': chr,
        'dict': dict, 'divmod': divmod, 'enumerate': enumerate, 'float': float,
        'format': format, 'hash': hash, 'hex': hex, 'int': int, 'isinstance': isinstance,
        'len': len, 'list': list, 'map': map, 'max': max, 'min': min, 'oct': oct,
        'ord': ord, 'pow': pow, 'range': range, 'repr': repr, 'reversed': reversed,
        'round': round, 'set': set, 'sorted': sorted, 'str': str, 'sum': sum,
        'tuple': tuple, 'zip': zip
    }
    
    safe_globals = {
        '__builtins__': safe_builtins,
    }
    
    # Inject standard safe libraries
    import math
    import re
    from PIL import Image, ImageFilter, ImageStat, ImageChops, ImageDraw
    import numpy as np

    safe_globals['math'] = math
    safe_globals['re'] = re
    safe_globals['Image'] = Image
    safe_globals['ImageFilter'] = ImageFilter
    safe_globals['ImageStat'] = ImageStat
    safe_globals['ImageChops'] = ImageChops
    safe_globals['ImageDraw'] = ImageDraw
    safe_globals['np'] = np
    safe_globals['numpy'] = np
    
    local_vars = {}
    
    try:
        # Compile and run function definition
        exec(code, safe_globals, local_vars)
        
        # Check that lf function is defined
        if 'lf' not in local_vars:
            return None, 0.0, True, "Function 'lf(metadata)' must be defined in the code."
            
        lf_func = local_vars['lf']
        
        # Invoke function
        result = lf_func(metadata)
        
        if result is None:
            return None, 1.0, True, ""
            
        # Parse return
        if isinstance(result, tuple):
            label_name = result[0]
            confidence = float(result[1])
        else:
            label_name = result
            confidence = 1.0
            
        if not label_name:
            return None, 1.0, True, ""
            
        # Match label name to project label
        if not hasattr(lf, '_label_cache'):
            lf._label_cache = {lbl.name.lower().strip(): lbl for lbl in lf.project.labels.all()}
            
        lbl_key = str(label_name).lower().strip()
        if lbl_key in lf._label_cache:
            return lf._label_cache[lbl_key], confidence, False, ""
        else:
            return None, 0.0, True, f"Label '{label_name}' returned by LF does not exist in project."
            
    except Exception as e:
        err_msg = traceback.format_exc()
        return None, 0.0, True, f"Runtime error: {str(e)}\n{err_msg}"

def execute_lf(lf, image):
    """
    Executes a labeling function on a ManuscriptImage and returns the result dict.
    """
    import time
    start_time = time.time()
    
    label = None
    confidence = 1.0
    abstain = True
    error_message = ""
    
    if not lf.active:
        return {
            'predicted_label': None,
            'confidence': 1.0,
            'abstain': True,
            'error_message': "LF is inactive",
            'execution_time': 0.0
        }
        
    metadata = image.metadata
    
    if lf.mode == 'rule':
        label, confidence, abstain = execute_rule_lf(lf, metadata)
    elif lf.mode == 'python':
        extended_metadata = dict(metadata) if metadata else {}
        if image.image:
            try:
                extended_metadata['__image_path__'] = image.image.path
            except ValueError:
                extended_metadata['__image_path__'] = None
        else:
            extended_metadata['__image_path__'] = None
            
        label, confidence, abstain, error_message = execute_python_lf(lf, extended_metadata)
        
    execution_time = time.time() - start_time
    
    return {
        'predicted_label': label,
        'confidence': confidence,
        'abstain': abstain,
        'error_message': error_message,
        'execution_time': execution_time
    }
