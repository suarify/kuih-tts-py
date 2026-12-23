"""English number/money/time normaliser (vendored, UNMODIFIED body).

Origin: the 'English normalizer (new in v1)' section of
  <HOME>/AppData/Local/Temp/opencode/yeeling-crystal/runs/20261217-yeeling-recovery/10/a01/inputs/frontend_v2_local.py
(see ORIGINS.md for SHA-256 of the source file).  Only this header was added.
"""
import re
import unicodedata


def strip_accents(text):
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return unicodedata.normalize('NFC', text)

# ---------------- English normalizer (new in v1) ----------------
EN_ONES = ['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen']
EN_TENS = ['','','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety']
EN_ORD_ONES = ['zeroth','first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth','eleventh','twelfth','thirteenth','fourteenth','fifteenth','sixteenth','seventeenth','eighteenth','nineteenth']
EN_MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']

def en_cardinal(n):
    n = int(n)
    if n < 20: return EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return EN_TENS[t] + ('' if r == 0 else ' ' + EN_ONES[r])
    if n < 1000:
        h, r = divmod(n, 100)
        return EN_ONES[h] + ' hundred' + ('' if r == 0 else ' and ' + en_cardinal(r))
    for size, word in ((10**6, 'million'), (10**3, 'thousand')):
        if n >= size:
            q, r = divmod(n, size)
            return en_cardinal(q) + ' ' + word + ('' if r == 0 else ' ' + en_cardinal(r))
    return str(n)

def en_ordinal(n):
    n = int(n)
    if n < 20: return EN_ORD_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        if r == 0: return EN_TENS[t].replace('y', 'ieth')
        return EN_TENS[t] + ' ' + EN_ORD_ONES[r]
    if n < 1000:
        h, r = divmod(n, 100)
        return EN_ONES[h] + (' hundredth' if r == 0 else ' hundred and ' + en_ordinal(r))
    return str(n) + 'th'

def en_digits(s):
    return ' '.join(EN_ONES[int(c)] for c in s if c.isdigit())

def _en_num_word(s):
    s = s.replace(',', '')
    if '.' in s:
        w, f = s.split('.', 1)
        return en_cardinal(int(w or '0')) + ' point ' + en_digits(f)
    return en_cardinal(int(s))

EN_MONTH_RE = r'(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)'
EN_MONTH_ABBR = {'jan':1,'feb':2,'mar':3,'apr':4,'may':5,'jun':6,'jul':7,'aug':8,'sep':9,'sept':9,'oct':10,'nov':11,'dec':12}

def en_normalize(text):
    t = strip_accents(str(text).replace('’', "'"))
    t = re.sub(r'\s+', ' ', t)

    def money(m):
        cur = m.group(1).lower()
        unit, sub = ('ringgit', 'sen') if cur == 'rm' else ('dollars', 'cents')
        amt = m.group(2).replace(',', '')
        if '.' in amt:
            w, f = amt.split('.', 1)
            sen = int((f + '00')[:2])
            return en_cardinal(int(w or '0')) + ' ' + unit + ('' if sen == 0 else ' and ' + en_cardinal(sen) + ' ' + sub)
        return en_cardinal(int(amt)) + ' ' + unit
    t = re.sub(r'\b(RM|USD|US\$)\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)', money, t, flags=re.I)
    t = re.sub(r'\$\s?(\d+(?:\.\d+)?)', lambda m: money(type('M', (), {'group': lambda s, i: m.group(1) if i == 2 else '$'})()), t)

    t = re.sub(r'(\d+(?:\.\d+)?)\s?%', lambda m: _en_num_word(m.group(1)) + ' percent', t)

    def time_m(m):
        h, mi = int(m.group(1)), int(m.group(2))
        sfx = (m.group(3) or '').lower().replace('.', '')
        words = en_cardinal(h) + ('' if mi == 0 else ' ' + en_cardinal(mi))
        if sfx == 'am': words += ' AM'
        elif sfx == 'pm': words += ' PM'  # Malaysian usage: "seven thirty p m" (was 'in the evening')
        return words
    t = re.sub(r'\b(\d{1,2}):(\d{2})\s?(a\.m\.|p\.m\.|am|pm)?\b', time_m, t, flags=re.I)

    def date_dmy(m):
        d, mo = int(m.group(1)), EN_MONTH_ABBR[m.group(2).lower()[:3]]
        y = m.group(3)
        out = 'the ' + en_ordinal(d) + ' of ' + EN_MONTHS[mo - 1]
        if y: out += ' ' + en_cardinal(int(y))
        return out
    def date_mdy(m):
        mo = EN_MONTH_ABBR[m.group(1).lower()[:3]] if m.group(1).lower()[:3] in EN_MONTH_ABBR else EN_MONTHS.index(m.group(1).capitalize()) + 1
        d = int(m.group(2)); y = m.group(3)
        out = 'the ' + en_ordinal(d) + ' of ' + EN_MONTHS[mo - 1]
        if y: out += ' ' + en_cardinal(int(y))
        return out
    t = re.sub(r'\b(\d{1,2})\s+(' + EN_MONTH_RE + r')\.?(?:\s+(\d{4}))?', date_dmy, t, flags=re.I)
    t = re.sub(r'\b(' + EN_MONTH_RE + r')\.?\s+(\d{1,2})(?:\s+(\d{4}))?', date_mdy, t, flags=re.I)
    t = re.sub(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b',
               lambda m: 'the ' + en_ordinal(int(m.group(1))) + ' of ' + EN_MONTHS[int(m.group(2)) - 1] + ' ' + en_cardinal(int(m.group(3))), t)

    t = re.sub(r'\b(\d+)(st|nd|rd|th)\b', lambda m: en_ordinal(int(m.group(1))), t, flags=re.I)
    t = re.sub(r'\b(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\b', lambda m: _en_num_word(m.group(1)) + ' to ' + _en_num_word(m.group(2)), t)

    def letter_code(m):
        letter = m.group(1)
        return letter + ' ' + en_digits(m.group(2))
    t = re.sub(r'\b([A-Za-z])-(\d+)\b', letter_code, t)
    t = re.sub(r'\b([A-Za-z])(\d+)\b', lambda m: letter_code(m) if len(m.group(0)) <= 4 else m.group(0), t)

    DIGIT_CTX = r'(?:code|otp|pin|number|no\.?|account|phone|tel\.?|unit|ref(?:erence)?|id)'
    t = re.sub(r'\b(' + DIGIT_CTX + r')((?:\s+(?!RM|USD|US\$)[A-Za-z]+){0,3}\s*:?\s*)(?!RM|USD|US\$)(\d[\d\- ]*\d|\d)\b(?![.,]\d)',
               lambda m: m.group(1) + m.group(2) + en_digits(re.sub(r'\D', '', m.group(3))), t, flags=re.I)

    UNITS_EN = [('km/h', 'kilometres per hour'), ('km', 'kilometres'), ('kg', 'kilograms'),
                ('cm', 'centimetres'), ('mm', 'millimetres'), ('ml', 'millilitres'), ('mg', 'milligrams')]
    for u, w in UNITS_EN:
        t = re.sub(r'(\d+(?:\.\d+)?)\s?' + re.escape(u) + r'\b', lambda m, w=w: _en_num_word(m.group(1)) + ' ' + w, t, flags=re.I)

    def plain_num(m):
        s = m.group(0).replace(',', '')
        if '.' in s: return _en_num_word(s)
        if (len(s) > 1 and s[0] == '0') or len(s) >= 8: return en_digits(s)
        return en_cardinal(int(s))
    t = re.sub(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?', plain_num, t)

    ABBR_EN = [(r'\bmr\.', 'mister'), (r'\bmrs\.', 'missus'), (r'\bdr\.', 'doctor'),
               (r'\bprof\.', 'professor'), (r'\bapprox\.', 'approximately'), (r'\bno\.', 'number'),
               (r'\btel\.', 'telephone'), (r'\bapt\.', 'apartment')]
    for pat, w in ABBR_EN:
        t = re.sub(pat, w, t, flags=re.I)

    t = t.replace('&', ' and ').replace('+', ' plus ').replace('=', ' equals ')
    t = re.sub(r'\s+', ' ', t).strip()
    t = re.sub(r'\s+([,.!?;:…])', r'\1', t)
    if str(text).rstrip().endswith('.') and t and t[-1] not in '.!?…':
        t += '.'
    return t

