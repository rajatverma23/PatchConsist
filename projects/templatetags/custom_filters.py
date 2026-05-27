from django import template

register = template.Library()

@register.filter
def dict_key(dictionary, key):
    """
    Look up key in dictionary.
    Usage: {{ my_dict|dict_key:my_key }}
    """
    if not dictionary:
        return None
    return dictionary.get(key)

@register.filter
def multiply(value, arg):
    """
    Multiplies the value by the argument.
    Usage: {{ value|multiply:100 }}
    """
    try:
        return float(value) * float(arg)
    except (ValueError, TypeError):
        return 0.0
