"""Formation cardinality policies with immutable historical compatibility."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_COUNTS={'line':5,'v':7,'ring':8,'grid':9,'staggered_3d':9}
STRUCTURES=tuple(DEFAULT_COUNTS)+('cross','diamond','double_column','pyramid','helix')

def formation_counts():
    """Legacy fixed-count map; new sampling uses formation_member_choices."""
    return dict(DEFAULT_COUNTS)

def formation_member_choices(config=None):
    config=json.loads((ROOT/'configs/dataset_config.json').read_text()) if config is None else config
    values=config.get('formation_member_count_choices',{k:list(range(5,11)) for k in STRUCTURES})
    if set(values)!=set(STRUCTURES) or any(not isinstance(v,list) or len(v)<2 or len(v)!=len(set(v)) or
            any(type(n) is not int or not 5<=n<=10 for n in v) for v in values.values()):
        raise ValueError('Every one of ten formations requires multiple member counts in [5,10]')
    return {k:list(v) for k,v in values.items()}

def validate_fixed_count(metadata,kind,count):
    declared=metadata.get('group_size_policy')
    if declared is None:return
    if declared=='sampled_per_formation_v2':
        if 'formation_member_count_choices' not in metadata:
            raise ValueError('Missing frozen variable-cardinality choices')
        choices=formation_member_choices(metadata)
        if kind not in STRUCTURES or kind not in choices or count not in choices[kind]:
            raise ValueError('Member count differs from frozen variable-cardinality choices')
        return
    if declared!='fixed_per_formation':raise ValueError('Unknown group size policy')
    mapping=metadata.get('formation_member_counts',{})
    if set(mapping)!=set(DEFAULT_COUNTS) or any(type(n) is not int or not 5<=n<=10 for n in mapping.values()):
        raise ValueError('Invalid fixed formation member-count mapping')
    if mapping.get(kind)!=count:raise ValueError('Member count differs from the fixed count for this formation')
