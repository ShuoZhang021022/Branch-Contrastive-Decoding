from __future__ import annotations

import re
from fractions import Fraction


def last_box(text):
    """Return last complete boxed payload; unclosed later boxes do not match."""
    found = None
    for match in re.finditer(r'\\boxed\s*\{',text):
        depth = 1
        start = pos = match.end()
        while pos<len(text) and depth:
            if text[pos]=='{' and (pos==0 or text[pos-1]!='\\'):
                depth+=1
            elif text[pos]=='}' and (pos==0 or text[pos-1]!='\\'):
                depth-=1
            pos+=1
        if depth==0:
            found=text[start:pos-1]
    return found


def final_box(text):
    if '</think>' not in text:
        return None
    return last_box(text.rsplit('</think>',1)[1])


def rational(text):
    """Exact integers/decimals/scientific notation or simple rational LaTeX."""
    text = text.strip().replace('\\,','').replace(' ','')
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',text)
    match = re.fullmatch(r'([+-]?)\\(?:d?frac|tfrac)\{([^{}]+)\}\{([^{}]+)\}',text)
    if match:
        value = rational(match[2])/rational(match[3])
        return -value if match[1]=='-' else value
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/[+-]?\d+)?',text):
        raise ValueError('Not a complete numeric answer')
    return Fraction(text)


def grade(dataset,reference,text,config,*,timeout_override='configured'):
    answer = final_box(text)
    if answer is None:
        return dict(correct=False,reason='missing_complete_final_box',extracted=None)
    if dataset=='gsm8k':
        gold=rational(reference)  # Invalid reference is a dataset error, not a wrong output.
        try:
            pred=rational(answer)
        except (ValueError,ZeroDivisionError):
            return dict(correct=False,reason='parse_failure',extracted=answer)
        return dict(correct=pred==gold,reason='numeric_equivalence',extracted=answer)
    from math_verify import parse,verify,LatexExtractionConfig
    timeout=config['timeout_seconds'] if timeout_override=='configured' else timeout_override
    kwargs=dict(extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback',
                extraction_mode='first_match',parsing_timeout=timeout,raise_on_error=True)
    gold=parse('\\boxed{'+reference+'}',**kwargs)
    if not gold:
        raise ValueError('Reference cannot be parsed by pinned Math-Verify')
    pred=parse('\\boxed{'+answer+'}',**kwargs)
    if not pred:
        return dict(correct=False,reason='parse_failure',extracted=answer)
    correct=verify(gold,pred,float_rounding=config['float_rounding'],
                   numeric_precision=config['numeric_precision'],strict=config['strict'],
                   allow_set_relation_comp=config['allow_set_relation_comp'],
                   timeout_seconds=timeout,raise_on_error=True)
    return dict(correct=bool(correct),reason='math_verify_equivalence',extracted=answer)

