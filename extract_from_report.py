"""Extrae las 12 etiquetas binarias desde el texto del informe de RMN de rodilla.

Criterios: docs/etiquetas.md
Uso en lote: fill_train.py
"""

from __future__ import annotations

import re
import unicodedata

LABELS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]

IMPRESSION_RE = re.compile(
    r"(?:^|\n)\s*"
    r"(?:impresi[oó]n(?:es)?|conclusi[oó]n(?:es)?|impression|impressions|"
    r"conclusion|conclusions|beoordeling|conclusie|besluit|"
    r"beurteilung|zusammenfassung|impress[aã]o|conclusione|"
    r"zaklyuchenie|заключение|συμπ[eέ]ρασμα|ευρηματ.?α\s*-\s*συμ|"
    r"sonu[cç]|sonuç|zakljucak|zaključak)\s*[:.\-]?\s*",
    re.I,
)

NEG_LEFT = re.compile(
    r"(?:"
    r"\bno\b.{0,25}(?:hay|se\s+\w+|evidence|definite|significant|acute|frank|tear|torn)?"
    r"|sin(?:\s+signos?(?:\s+propios)?\s+de|\s+caracteres?\s+propios\s+de)?"
    r"|ausencia\s+de|without|absence\s+of|unremarkable|fails\s+to"
    r"|intact[oaes]*|integro[sa]?|conservad[oa]s?"
    r"|dentro\s+de\s+l[ií]mites\s+normales|within\s+normal"
    r"|normal(?:es|e|dir|da|de)?"
    r"|geen|zonder|niet\s+aanwezig"
    r"|kein[e]?|ohne|unauffaellig|unauffäll"
    r"|pas\s+de|aucune|sans\s+(?:signe|rupture|dechirure)?"
    r"|sem\s+(?:sinais|ruptura)?|nao\s+ha|não\s+há"
    r"|ne\s+nalazi(?:\s+se)?|bez\s+znakova|nema"
    r"|yok(?:tur)?|görülmedi"
    r"|χωρίς|δεν\s+(?:παρατηρ|ελέγχ|παρουσ)"
    r"|н[ея]ма(?:\s+данни\s+за)?|без\s+(?:мр\s+)?данни"
    r"|not\s+(?:torn|seen|present|identified|demonstrated)"
    r"|is\s+not\s+torn"
    r")\s*$",
    re.I,
)

NEG_RIGHT = re.compile(
    r"^\s*(?:"
    r"is\s+(?:intact|normal|preserved|unremarkable|not\s+torn)"
    r"|are\s+(?:intact|normal|preserved|unremarkable|not\s+torn)"
    r"|intact[oaes]*|integro[sa]?|conservad[oa]s?"
    r"|dentro\s+de\s+l[ií]mites\s+normales|within\s+normal(?:\s+limits)?"
    r"|normal(?:es|e|dir)?"
    r"|not\s+torn|is\s+not\s+torn|no\s+(?:tear|fracture|effusion)"
    r"|sin(?:\s+signos?)?(?:\s+de)?\s+(?:rotura|alteraciones|desgarro)"
    r"|unauffaellig|unauffällig|intakt|intact"
    r"|б\.?\s?о\.?"
    r"|χωρίς|εντός\s+του\s+φυσιολογικού"
    r")",
    re.I,
)

PATH_LIG_MEN = re.compile(
    r"rotura|rupture|ruptur|desgarro|tears?|torn|scheur|riss(?:e)?"
    r"|lesi[oó]n(?:es)?|injury|injuries|sprain|entorse|esguince"
    r"|discontinuidad|disruption|discontin|attenuat"
    r"|amputaci[oó]n|maceration|maceraci"
    r"|bucket[\s-]?handle|ramp\s+lezija|ramp\s+lesion"
    r"|yirtik|yırtık|skasvane|скъсване|увреда|ρήξη|ρήξεις"
    r"|kompletn[ae]|parcijaln|partial\s+tear|complete\s+tear"
    r"|grade\s*[123]|grado\s*[123]|grade\s*ii",
    re.I,
)

PATH_OA = re.compile(
    r"artrosis|osteoarthrit|osteoartros|gonartros|gonarthrose"
    r"|chondropat|condropat|chondromal|hondromal|chondrosis"
    r"|ulcera\s+condral|[uú]lceras?\s+condrales"
    r"|cartilage\s+(?:loss|defect|fissur|thinning|heterogen)"
    r"|full[\s-]?thickness\s+cartilage|chondral\s+(?:loss|defect|ulcer|fissur|injury|lesion)"
    r"|osteophyt|osteofit|espol[oó]n|spurring"
    r"|kraakbeenlijden|knorpel(?:belag)?(?:läsion|schaden|risse)?"
    r"|denud|chondrale\s+risse|fissuration"
    r"|остеоартрит|гонартроз|χονδροπ"
    r"|kıkırdak\s+kayıp|kikir dak"
    r"|cambios\s+degenerativos|degenerative\s+(?:change|joint|osteo)"
    r"|tricompart",
    re.I,
)

PATH_EFF = re.compile(
    r"derrame|effusion|efusi[oó]n|hidartrosis|hydarthrose|hemarthros"
    r"|hemartrosis|joint\s+fluid|l[ií]quido\s+articular"
    r"|epanchement|[eé]panchement|gewrichtsvocht|hydrops"
    r"|gelenkserguss|gelenkerguss|erguss"
    r"|izljev|izliv|стаен\s+излив|ставен\s+излив"
    r"|συλλογ[ήη]\s+υγρο[uύ]|ύδραρθρο|υδραρθρο"
    r"|mayii|sivi\s+miktari|sıvı\s+miktarı"
    r"|vocht",
    re.I,
)

PATH_SYN = re.compile(
    r"synovitis|sinovitis|synovialitis|reizsynovial"
    r"|hipertrofia\s+sinovial|synovial\s+(?:thickening|hypertrophy|proliferation)"
    r"|thickend\s+synovial|thickened\s+synovial"
    r"|hypertrophy\s+of\s+the\s+synovium|inflamaci[oó]n\s+sinovial"
    r"|синовит",
    re.I,
)

PATH_BAKER = re.compile(
    r"baker'?s?|quiste\s+popl[ií]teo|popliteal\s+cyst|kyste\s+poplit"
    r"|baker\s+cista|baker\s+cyste|бекерова\s+киста|киста\s+на\s+бейкер"
    r"|popliteale\s+zyste|zyste\s+baker",
    re.I,
)

PATH_CONT = re.compile(
    r"bone\s+bruise|bone\s+contusion|contusi[oó]n(?:es)?\s+[oó]seas?"
    r"|osseous\s+contusion|contusion\s+osseuse|knochenprellung|bone\s+bruis"
    r"|botcontusie|костна\s+контуз|θλάση\s+οστο"
    r"|suspect\s+bone\s+contusion|compatible\s+with\s+contusion",
    re.I,
)

PATH_FX = re.compile(
    r"\bfractures?\b|\bfracturas?\b|\bfraktur(?:en)?\b|\bfrattura\b"
    r"|insufficiency\s+fracture|stress\s+fracture"
    r"|l[ií]nea\s+de\s+fractura|fracture\s+line"
    r"|κάταγμα|перелом|\bk[iı]r[iı]k\b",
    re.I,
)

# Anatomía
ACL_ANAT = re.compile(
    r"\bacl\b|ligamento\s+cruzado\s+anterior|cruzado\s+anterior"
    r"|anterior\s+cruciate|\blca\b(?!\s*y\s*lcp)"
    r"|voorste\s+kruisband|\bvkb\b|vorderes\s+kreuzband"
    r"|ligament\s+crois[eé]\s+ant[eé]rieur"
    r"|prednj[aei]\s+kri[zž]n|ön\s+[cç]apraz"
    r"|предн(?:а|ата)\s+кръстн|πρόσθι(?:ος|ου)\s+χιαστ"
    r"|chiasti\s+anteriori?",
    re.I,
)

PCL_ANAT = re.compile(
    r"\bpcl\b|cruzado\s+posterior|posterior\s+cruciate|\blcp\b"
    r"|achterste\s+kruisband|hinteres\s+kreuzband"
    r"|crois[eé]\s+post[eé]rieur|arka\s+[cç]apraz"
    r"|задна(?:та)?\s+кръстн|stražnj[aei]\s+kri[zž]n",
    re.I,
)

MCL_ANAT = re.compile(
    r"\bmcl\b|ligamento\s+colateral\s+medial|colateral\s+medial"
    r"|medial\s+collateral|ligamento\s+lateral\s+interno"
    r"|binnenband|innenband|ligament\s+collat[eé]ral\s+m[eé]dial"
    r"|medijaln[aei]\s+kolateral|medyal\s+kollateral"
    r"|медиален\s+колатерал|έσω\s+πλάγι",
    re.I,
)

MPFL_ANAT = re.compile(
    r"patellofemoral\s+ligament|\bmpfl\b|aleta\s+rotuliana"
    r"|retin[aá]culo",
    re.I,
)

MEN_MED_ANAT = re.compile(
    r"menisco\s+(?:medial|interno)|medial\s+meniscus|interno\s+del\s+menisco"
    r"|menisc(?:o|us|üs)\s+med(?:ial|yal)|innenmenisk"
    r"|media(?:al)?e?\s+menisc|m[eé]nisque\s+m[eé]dial"
    r"|medijaln(?:og|i|og)?\s+menisk|έσω\s+μηνίσκ"
    r"|медиален(?:ия)?\s+мениск|задния\s+рог\s+на\s+медиалния\s+мениск"
    r"|menisco\s+interno|rotura\s+de\s+menisco\s+interno",
    re.I,
)

MEN_LAT_ANAT = re.compile(
    r"menisco\s+(?:lateral|externo)|lateral\s+meniscus"
    r"|aussenmenisk|außenmenisk|laterale?\s+menisc"
    r"|m[eé]nisque\s+lat[eé]ral|lateraln(?:og|i)?\s+menisk"
    r"|έξω\s+μηνίσκ|латерален(?:ия)?\s+мениск"
    r"|menisco\s+externo",
    re.I,
)

MED_OA_ANAT = re.compile(
    r"compartimento\s+medial|medial\s+compartment|femorotibial\s+medial"
    r"|artrosis\s+(?:femorotibial\s+)?medial|medial\s+(?:oa|osteoarthr|compartment\s+cartilage)"
    r"|c[oó]ndilo\s+femoral\s+medial|platillo\s+tibial\s+medial"
    r"|medial\s+(?:femoral\s+condyle|tibial\s+plateau)|zona\s+de\s+carga\s+del\s+c[oó]ndilo\s+femoral\s+medial"
    r"|mediaal(?:e)?\s+femorotibia|mediale[nm]?\s+kompart"
    r"|m[eé]dial(?:e)?\s+compartiment|medijaln(?:om|i)\s+kompartment"
    r"|медиалн(?:ата|ия|а)\s+(?:страна|кондил)|έσω\s+διαμέρισμα"
    r"|mediale\s+seite\s+der\s+stava|gonartroz[ae].{0,40}medijal",
    re.I,
)

LAT_OA_ANAT = re.compile(
    r"compartimento\s+lateral|lateral\s+compartment|femorotibial\s+lateral"
    r"|artrosis\s+(?:femorotibial\s+)?lateral|lateral\s+(?:oa|osteoarthr|compartment\s+cartilage)"
    r"|c[oó]ndilo\s+femoral\s+lateral|platillo\s+tibial\s+lateral"
    r"|lateral\s+(?:femoral\s+condyle|tibial\s+plateau)"
    r"|lateraal(?:e)?\s+femorotibia|laterale[nm]?\s+kompart"
    r"|lat[eé]ral(?:e)?\s+compartiment|έξω\s+διαμέρισμα"
    r"|латералн",
    re.I,
)

PF_OA_ANAT = re.compile(
    r"patel(?:l)?ofemoral|femoropatel(?:ar|air|arn|aire)?"
    r"|retropatel|r[eé]tropatellaire"
    r"|tr[oó]clea|trochlea|trochle[ae]"
    r"|cart[ií]lago\s+rotuliano|patellar\s+(?:and\s+trochlear\s+)?cartilage"
    r"|patellar\s+facet|faceta\s+\w+\s+(?:de\s+la\s+)?r[oó]tula"
    r"|articulaci[oó]n\s+(?:patelofemoral|femoropatelar)"
    r"|patellofemoral\s+joint|femoropatellar"
    r"|r[oó]tula(?!\s+tend)|patella(?!r\s+tendon)"
    r"|пател(?:а|ата|офемор)|επιγονατ|τροχιλ",
    re.I,
)

PF_EXCLUDE = re.compile(
    r"patellofemoral\s+ligament|\bmpfl\b|retin[aá]cul",
    re.I,
)

CRUCIATE_BOTH = re.compile(
    r"ligamentos\s+cruzados|cruciate\s+ligaments|kruisbanden"
    r"|vorderes\s+und\s+hinteres\s+kreuzband|kreuzb[aä]nder"
    r"|chiasti|χιαστο[ίι]|предна\s+и\s+задна\s+кръстн"
    r"|[oö]n\s+[cç]apraz\s+ba[gğ].{0,30}arka\s+[cç]apraz"
    r"|cruzados\s+y\s+colaterales|kruisbanden\s+en",
    re.I,
)

COLLATERAL_BOTH = re.compile(
    r"ligamentos\s+colaterales|collateral\s+ligaments"
    r"|colaterales|kollateralbandapparat|yan\s+ba[gğ]lar"
    r"|πλάγιοι|колатерални\s+лигаменти|medial\s+and\s+lateral\s+collateral",
    re.I,
)

TRICOMP = re.compile(
    r"tricompart(?:mental|imental|imentale)?|tres\s+compartimentos"
    r"|tricompartimental|all\s+three\s+compartments",
    re.I,
)

AVN = re.compile(
    r"necrosis\s+avascular|osteonecrosis|avascular\s+necrosis"
    r"|osteonecrose|avn\b",
    re.I,
)


def normalize(text: str) -> str:
    text = text.replace("\u00b5", "μ").replace("µ", "μ")
    text = unicodedata.normalize("NFKC", text)
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    folded = folded.lower()
    folded = folded.replace("ß", "ss")
    folded = re.sub(r"[\u2010-\u2015]", "-", folded)
    folded = re.sub(r"\s+", " ", folded)
    return folded


def split_report(text: str) -> tuple[str, str]:
    parts = IMPRESSION_RE.split(text, maxsplit=1)
    if len(parts) == 1:
        return text, ""
    return parts[0], parts[1]


CLAUSE_NEG = re.compile(
    r"\b(?:no|sin|without|geen|kein[e]?|ohne|aucune|sans|pas\s+de|nicht|"
    r"nema|χωρίς|н[ея]ма|yoktur|not|unremarkable|intact)\b",
    re.I,
)


def _clause_bounds(text: str, start: int) -> tuple[int, int]:
    left = start
    for i in range(start - 1, max(-1, start - 180), -1):
        if text[i] in ".\n;":
            left = i + 1
            break
    else:
        left = max(0, start - 180)
    right = len(text)
    for i in range(start, min(len(text), start + 160)):
        if text[i] in ".\n;":
            right = i
            break
    return left, right


def _negated(text: str, start: int, end: int, left: int = 90, right: int = 70) -> bool:
    pre = text[max(0, start - left) : start]
    post = text[end : min(len(text), end + right)]
    if NEG_LEFT.search(pre[-90:]):
        return True
    if NEG_RIGHT.match(post[:80]):
        return True
    # "Fractures : Aucune" / "Bone Bruise" tras "Kein X oder Y"
    if re.match(
        r"\s*:?\s*(aucune|none|no|nein|geen|yok|χωρίς|absent|negativ)",
        post[:40],
    ):
        return True
    c0, c1 = _clause_bounds(text, start)
    clause_pre = text[c0:start]
    if CLAUSE_NEG.search(clause_pre):
        return True
    around = pre[-40:] + " " + post[:40]
    if re.search(
        r"(?:no|sin|without|geen|kein|ohne|not)\s+\w{0,25}\s*(?:tear|rotura|rupture|fracture|effusion|derrame|contusion|baker|cyst|bruise)",
        around,
    ):
        return True
    return False


def _hits(text: str, anat: re.Pattern, path: re.Pattern, dist: int = 110) -> bool:
    """Patología y anatomía tienen que coincidir en la misma cláusula."""
    for m in anat.finditer(text):
        if MPFL_ANAT.search(text[max(0, m.start() - 20) : m.end() + 20]) and anat is MCL_ANAT:
            continue
        c0, c1 = _clause_bounds(text, m.start())
        if c1 - c0 < 25:
            c0 = max(0, m.start() - dist)
            c1 = min(len(text), m.end() + dist)
        window = text[c0:c1]
        pm = path.search(window)
        if not pm:
            continue
        abs_start = c0 + pm.start()
        abs_end = c0 + pm.end()
        if _negated(text, abs_start, abs_end) or _negated(text, m.start(), m.end()):
            continue
        return True
    return False


def _explicit_normal(text: str, anat: re.Pattern) -> bool:
    for m in anat.finditer(text):
        if _negated(text, m.start(), m.end(), left=50, right=80):
            return True
        post = text[m.end() : m.end() + 80]
        if re.search(
            r"(?:intact|normal|preserved|unremarkable|intakt|integro|conservad|"
            r"sin alteraciones|within normal|б\.?\s?ο\.?|б\.?\s?о\.?|"
            r"en tos tou physiologikou|εντός του φυσιολογικού|normaldir)",
            post,
        ):
            return True
    return False


def _state(text: str, anat: re.Pattern, path: re.Pattern, dist: int = 110) -> str:
    if not text.strip():
        return "unk"
    if _hits(text, anat, path, dist=dist):
        return "pos"
    if _explicit_normal(text, anat):
        return "neg"
    return "unk"


def _merge(imp: str, body: str) -> int:
    if imp == "pos":
        return 1
    if imp == "neg":
        return 0
    if body == "pos":
        return 1
    return 0


def _effusion_state(text: str) -> str:
    if not text.strip():
        return "unk"
    found_pos = False
    found_neg = False
    for m in PATH_EFF.finditer(text):
        if _negated(text, m.start(), m.end()):
            found_neg = True
            continue
        # "vocht" solo si es articular / gewricht
        token = m.group(0)
        if token == "vocht" and not re.search(r"gewricht|joint|artic", text[max(0, m.start() - 30) : m.end() + 20]):
            continue
        found_pos = True
    if found_pos:
        return "pos"
    if found_neg:
        return "neg"
    if re.search(r"no knee effusion|sin derrame|kein gelenk(?:s)?erguss|χωρίς ενδαρθρική", text):
        return "neg"
    return "unk"


def _simple_path_state(text: str, path: re.Pattern) -> str:
    if not text.strip():
        return "unk"
    found_pos = False
    found_neg = False
    for m in path.finditer(text):
        if _negated(text, m.start(), m.end()):
            found_neg = True
            continue
        found_pos = True
    if found_pos:
        return "pos"
    if found_neg:
        return "neg"
    return "unk"


def _contusion_state(text: str) -> str:
    """Contusión ósea; no AVN, no edema degenerativo, no contusión muscular."""
    if not text.strip():
        return "unk"
    found_pos = False
    found_neg = False
    for m in PATH_CONT.finditer(text):
        ctx = text[max(0, m.start() - 40) : m.end() + 40]
        if re.search(r"muscle|muscular|popliteus muscle|quadriceps muscle", ctx):
            continue
        if _negated(text, m.start(), m.end()):
            found_neg = True
            continue
        found_pos = True
    if found_pos:
        return "pos"
    if found_neg or re.search(r"no (?:fracture or )?bone contusion|sin contusi", text):
        return "neg"
    return "unk"


def _fracture_state(text: str) -> str:
    if not text.strip():
        return "unk"
    found_pos = False
    found_neg = False
    for m in PATH_FX.finditer(text):
        if AVN.search(text[max(0, m.start() - 50) : m.end() + 50]) and not re.search(
            r"fractur", m.group(0)
        ):
            continue
        if _negated(text, m.start(), m.end()):
            found_neg = True
            continue
        found_pos = True
    if found_pos:
        return "pos"
    if found_neg or re.search(r"fractures\s*:\s*aucune|no fracture is seen|sin fractura", text):
        return "neg"
    return "unk"


def _meniscus_state(text: str, side: str) -> str:
    anat = MEN_MED_ANAT if side == "med" else MEN_LAT_ANAT
    other = MEN_LAT_ANAT if side == "med" else MEN_MED_ANAT
    if not text.strip():
        return "unk"
    # "rotura de menisco interno/externo" ya cubierto por anat
    st = _state(text, anat, PATH_LIG_MEN, dist=120)
    if st != "unk":
        return st
    # ambos meniscos normales
    if re.search(
        r"(?:ambos\s+meniscos|menisci|meniskus|μηνίσκοι|meniskusler)\s+"
        r"(?:normal|intact|unauffaellig|εντός|normaldir)",
        text,
    ) or re.search(r"menisci\s+(?:are\s+)?(?:normal|intact|not\s+torn)", text):
        return "neg"
    # no confundir con el otro menisco
    if other.search(text) and not anat.search(text):
        return "unk"
    return "unk"


def _oa_state(text: str, which: str) -> str:
    if not text.strip():
        return "unk"
    if TRICOMP.search(text) and PATH_OA.search(text):
        if not _negated(text, TRICOMP.search(text).start(), TRICOMP.search(text).end()):
            return "pos"

    if which == "pf":
        for m in PF_OA_ANAT.finditer(text):
            if PF_EXCLUDE.search(text[max(0, m.start() - 15) : m.end() + 25]):
                continue
            window = text[max(0, m.start() - 110) : m.end() + 110]
            pm = PATH_OA.search(window)
            if not pm:
                continue
            if _negated(text, m.start(), m.end()) or _negated(
                text, max(0, m.start() - 110) + pm.start(), max(0, m.start() - 110) + pm.end()
            ):
                continue
            return "pos"
        if re.search(r"patellofemoral joint.{0,80}without chondral", text):
            return "neg"
        return "unk"

    anat = MED_OA_ANAT if which == "med" else LAT_OA_ANAT
    for m in anat.finditer(text):
        window = text[max(0, m.start() - 100) : m.end() + 100]
        # no contar artrosis de tróclea/rótula como femorotibial
        if re.search(r"trocle|trochle|rotul|patel(?:l)?a|femoropatel|patellofemoral", window):
            if not re.search(r"femorotibial|compartment|platillo|tibial\s+plateau|condilo femoral", window):
                continue
        pm = PATH_OA.search(window)
        if not pm:
            continue
        if _negated(text, m.start(), m.end()):
            continue
        return "pos"
    if re.search(
        r"cart[ií]lagos?\s+de\s+los\s+compartimentos\s+femorotibiales\s+sin\s+alteraciones",
        text,
    ):
        return "neg"
    return "unk"


def _acl_state(text: str) -> str:
    st = _state(text, ACL_ANAT, PATH_LIG_MEN, dist=100)
    if st != "unk":
        return st
    if _explicit_normal(text, CRUCIATE_BOTH) or _explicit_normal(text, ACL_ANAT):
        return "neg"
    return "unk"


def _mcl_state(text: str) -> str:
    st = _state(text, MCL_ANAT, PATH_LIG_MEN, dist=100)
    if st != "unk":
        return st
    if _explicit_normal(text, COLLATERAL_BOTH) or _explicit_normal(text, MCL_ANAT):
        return "neg"
    return "unk"


def extract_labels(report: str) -> list[int]:
    """Devuelve 12 enteros 0/1 en el orden de LABELS."""
    body_raw, imp_raw = split_report(report)
    body = normalize(body_raw)
    imp = normalize(imp_raw)

    def both(fn):
        return _merge(fn(imp), fn(body))

    return [
        both(_acl_state),
        both(_mcl_state),
        both(lambda t: _meniscus_state(t, "med")),
        both(lambda t: _meniscus_state(t, "lat")),
        both(lambda t: _oa_state(t, "med")),
        both(lambda t: _oa_state(t, "lat")),
        both(lambda t: _oa_state(t, "pf")),
        both(_effusion_state),
        both(_simple_path_state_syn),
        both(_simple_path_state_baker),
        both(_contusion_state),
        both(_fracture_state),
    ]


def _simple_path_state_syn(text: str) -> str:
    return _simple_path_state(text, PATH_SYN)


def _simple_path_state_baker(text: str) -> str:
    return _simple_path_state(text, PATH_BAKER)


EXAMPLE = (
    "Técnica: RMN de la rodilla. Resultados: Rotura de menisco interno. "
    "Signo de necrosis avascular subcondral en el cóndilo femoral medial. "
    "Artrosis femorotibial medial. Derrame. Impresión: Rotura de menisco interno. "
    "Signo de necrosis avascular subcondral en el cóndilo femoral medial. "
    "Artrosis femorotibial medial. Derrame."
)


def _self_check() -> None:
    got = extract_labels(EXAMPLE)
    expected = [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    assert got == expected, f"ejemplo fallo: {got} != {expected}"


if __name__ == "__main__":
    _self_check()
    print("ok", ",".join(map(str, extract_labels(EXAMPLE))))
