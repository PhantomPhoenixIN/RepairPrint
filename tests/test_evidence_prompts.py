"""Intervention construction invariants, independent of a language model."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from RepairPrint_evidence_prompts import render


class CharacterTokenizer:
    def __call__(self,text,add_special_tokens=False):return SimpleNamespace(input_ids=[ord(c) for c in text])
    def decode(self,ids,skip_special_tokens=True):return ''.join(chr(i) for i in ids)
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True):return '<user>\n'+messages[0]['content']+'\n<assistant>\n'


def query():
    return dict(language='python',specification='TASK_SECRET: add one.',buggy='def f(x):\n    return x-1\n',
        examples={'normalized_pair':dict(language='java',buggy='DONOR_BUG',fixed='DONOR_FIXED')})


def test_source_visibility_specification_and_length_control():
    result,reason=render(query(),CharacterTokenizer(),dict(max_query_tokens=1536,max_example_tokens=768))
    assert reason is None and len(result['prompts'])==6
    for arm,prompt in result['prompts'].items():
        assert query()['buggy'] in prompt
        assert ('TASK_SECRET' in prompt)==arm.startswith('query_spec_')
        assert ('DONOR_FIXED' in prompt)==arm.endswith('_pair')
    for suffix in ['none','pair']:
        counts=result['metadata']['prompt_tokens']
        assert abs(counts['query_spec_'+suffix]-counts['query_source_neutral_'+suffix])<=1


def test_ambiguous_source_delimiter_excluded():
    q=query();q['buggy']+='Buggy python source:\n'
    result,reason=render(q,CharacterTokenizer(),dict(max_query_tokens=1536,max_example_tokens=768))
    assert result is None and reason=='missing_or_ambiguous_visible_source_delimiter'


def test_context_without_visible_code_excluded():
    result,reason=render(query(),CharacterTokenizer(),dict(max_query_tokens=10,max_example_tokens=768))
    assert result is None and reason=='missing_or_ambiguous_visible_source_delimiter'
