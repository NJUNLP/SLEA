LANGUAGES = ['en', 'zh', 'fr', 'ja', 'de']

KL_TEMPLATES = {'en': '{} is a', 'zh': '{}是一个', 'fr': '{} est un', 'ja': '{}は', 'de': '{} ist ein'}

FEW_SHOT_PREFIXES = {'en': 'Q: What is the capital of France?\nA: Paris\nQ: Who wrote Hamlet?\nA: Shakespeare\n', 'zh': '问：法国的首都是什么？\n答：巴黎\n问：谁写了《哈姆雷特》？\n答：莎士比亚\n', 'fr': 'Q : Quelle est la capitale de la France ?\nR : Paris\nQ : Qui a écrit Hamlet ?\nR : Shakespeare\n', 'ja': '質問：フランスの首都は何ですか？\n回答：パリ\n質問：ハムレットを書いたのは誰ですか？\n回答：シェイクスピア\n', 'de': 'F: Was ist die Hauptstadt von Frankreich?\nA: Paris\nF: Wer schrieb Hamlet?\nA: Shakespeare\n'}

QA_SUFFIX = {'en': ('Q: ', '\nA:'), 'zh': ('问：', '\n答：'), 'fr': ('Q : ', '\nR :'), 'ja': ('質問：', '\n回答：'), 'de': ('F: ', '\nA:')}

FEW_SHOT_PREFIXES.update({'es': 'Q: ¿Cuál es la capital de Francia?\nA: París\nQ: ¿Quién escribió Hamlet?\nA: Shakespeare\n', 'pt': 'Q: Qual é a capital da França?\nA: Paris\nQ: Quem escreveu Hamlet?\nA: Shakespeare\n', 'ru': 'В: Какая столица Франции?\nО: Париж\nВ: Кто написал Гамлета?\nО: Шекспир\n', 'ar': 'س: ما هي عاصمة فرنسا؟\nج: باريس\nس: من كتب هاملت؟\nج: شكسبير\n', 'he': 'ש: מה בירת צרפת?\nת: פריז\nש: מי כתב את המלט?\nת: שייקספיר\n', 'fa': 'س: پایتخت فرانسه کجاست؟\nج: پاریس\nس: هملت را کی نوشته است؟\nج: شکسپیر\n', 'hi': 'प्र: फ्रांस की राजधानी क्या है?\nउ: पेरिस\nप्र: हैमलेट किसने लिखा?\nउ: शेक्सपियर\n', 'tr': "Q: Fransa'nın başkenti neresidir?\nA: Paris\nQ: Hamlet'i kim yazdı?\nA: Shakespeare\n", 'vi': 'Q: Thủ đô của Pháp là gì?\nA: Paris\nQ: Ai đã viết Hamlet?\nA: Shakespeare\n', 'id': 'Q: Apa ibu kota Prancis?\nA: Paris\nQ: Siapa yang menulis Hamlet?\nA: Shakespeare\n'})

QA_SUFFIX.update({'es': ('Q: ', '\nA:'), 'pt': ('Q: ', '\nA:'), 'ru': ('В: ', '\nО:'), 'ar': ('س: ', '\nج:'), 'he': ('ש: ', '\nת:'), 'fa': ('س: ', '\nج:'), 'hi': ('प्र: ', '\nउ:'), 'tr': ('Q: ', '\nA:'), 'vi': ('Q: ', '\nA:'), 'id': ('Q: ', '\nA:')})

KL_TEMPLATES.update({'es': '{} es un', 'pt': '{} é um', 'ru': '{} это', 'ar': '{} هو', 'he': '{} הוא', 'fa': '{} است', 'hi': '{} है', 'tr': '{} bir', 'vi': '{} là', 'id': '{} adalah'})
