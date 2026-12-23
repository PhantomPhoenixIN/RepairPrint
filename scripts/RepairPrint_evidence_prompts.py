"""Render fixed-source evidence interventions without using test outcomes."""
import hashlib


def render(query, tokenizer, configuration):
    def encode(text):return tokenizer(text,add_special_tokens=False).input_ids
    def reserve(text,budget):return tokenizer.decode(encode(text)[:budget],skip_special_tokens=True)
    header=f"Repair the bug in this {query['language']} program. Return the entire corrected source file, preserving the public entry point, with no explanation.\n\n"
    marker=f"Buggy {query['language']} source:\n"
    context=reserve(f"Task specification:\n{query['specification']}\n{marker}{query['buggy']}",configuration['max_query_tokens'])
    if context.count(marker)!=1:return None,'missing_or_ambiguous_visible_source_delimiter'
    visible=context.split(marker,1)[1]
    if not visible.strip():return None,'empty_visible_source'
    source_context=marker+visible
    example=query['examples']['normalized_pair']
    pair=reserve(f"Historical buggy implementation in {example['language']}:\n{example['buggy']}\nHistorical corrected implementation:\n{example['fixed']}",configuration['max_example_tokens'])
    def chat(text,demo=''):
        return tokenizer.apply_chat_template([dict(role='user',content=header+(demo+'\n\n' if demo else '')+text)],tokenize=False,add_generation_prompt=True)
    prompts={}
    for suffix,demo in [('none',''),('pair',pair)]:
        spec=chat(context,demo);source=chat(source_context,demo)
        target=len(encode(spec))
        filler=encode('Use only the visible target source and preserve its declared interface. '*(target+32))
        def padded(k):
            text=tokenizer.decode(filler[:k],skip_special_tokens=True)
            return chat(text+'\n\n'+source_context,demo)
        lower,upper=0,min(len(filler),target+128)
        while lower<upper:
            middle=(lower+upper)//2
            if len(encode(padded(middle)))<target:lower=middle+1
            else:upper=middle
        candidates=[padded(k) for k in range(max(0,lower-40),min(len(filler),lower+40)+1)]
        matched=min(candidates,key=lambda text:abs(len(encode(text))-target))
        if abs(len(encode(matched))-target)>1:raise RuntimeError('Final-prompt length matching failed; no silent exclusion')
        prompts['query_source_'+suffix]=source
        prompts['query_source_neutral_'+suffix]=matched
        prompts['query_spec_'+suffix]=spec
    metadata=dict(visible_source_sha256=hashlib.sha256(visible.encode()).hexdigest(),
                  visible_source_chars=len(visible),source_from_original_clipped_context=True,
                  prompt_tokens={key:len(encode(value)) for key,value in prompts.items()})
    return dict(prompts=prompts,metadata=metadata),None
