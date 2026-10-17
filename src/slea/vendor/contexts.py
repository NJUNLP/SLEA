from __future__ import annotations

from .generate import generate_fast


CONTEXT_TEMPLATES_CACHE = {}


LANG_CONTEXT_SEEDS = {'en': ['The', 'Therefore', 'Because', 'I', 'You'], 'zh': ['这', '因此', '因为', '我', '你'], 'fr': ['Le', 'Donc', 'Parce que', 'Je', 'Vous'], 'ja': ['これは', 'したがって', 'なぜなら', '私は', 'あなたは'], 'de': ['Der', 'Deshalb', 'Weil', 'Ich', 'Sie']}


def get_context_templates(model, tok, lang='en'):
    global CONTEXT_TEMPLATES_CACHE
    if lang not in CONTEXT_TEMPLATES_CACHE:
        seeds = LANG_CONTEXT_SEEDS.get(lang, LANG_CONTEXT_SEEDS['en'])
        CONTEXT_TEMPLATES_CACHE[lang] = [['{}']] + [[f.replace('{', ' ').replace('}', ' ') + '. {}' for f in generate_fast(model, tok, seeds, n_gen_per_prompt=n_gen // 5, max_out_len=length)] for length, n_gen in [(10, 5)]]
        print(f'Cached context templates [{lang}] {CONTEXT_TEMPLATES_CACHE[lang]}')
    return CONTEXT_TEMPLATES_CACHE[lang]
