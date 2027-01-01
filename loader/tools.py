"""Tools for gemma_chat.py. No API keys. Run `python tools.py` to test them all.

calculator, date_time and holidays work offline. weather uses Open-Meteo. web_search asks the SearXNG on this board first
and falls back to DuckDuckGo's official answer service plus Wikipedia. Only the search words or city name leave the board."""
import ast, datetime as dt, html, itertools, json, math, operator as op, os, re, sys, urllib.error, urllib.parse, urllib.request
from zoneinfo import ZoneInfo, available_timezones
HERE = os.path.dirname(os.path.abspath(__file__)); UA = "Mozilla/5.0 (compatible; gemma-chat/1.0)"
SETTINGS = {"searxng": "http://127.0.0.1:8888", "country": "", "city": ""}
try: SETTINGS.update(json.load(open(os.path.join(HERE, "settings.json"))))
except FileNotFoundError: pass

def fetch(url, data=None, timeout=12, limit=2_000_000):
    r = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode() if data else None, headers={"User-Agent": UA, "Accept-Language": "en"})
    with urllib.request.urlopen(r, timeout=timeout) as f: return f.read(limit).decode("utf-8", "replace")

def local_zone():
    try: return os.path.realpath("/etc/localtime").split("zoneinfo/")[1]
    except IndexError: return "UTC"
def home_country():
    if SETTINGS["country"]: return SETTINGS["country"].upper()
    z = {"Asia/Calcutta": "Asia/Kolkata"}.get(local_zone(), local_zone())
    try:
        for l in open("/usr/share/zoneinfo/zone.tab"):
            p = l.rstrip("\n").split("\t")
            if l[0] != "#" and p[2] == z: return p[0]
    except OSError: pass
    return ""

# ---------------------------------------------------------------- calculator: arithmetic only, never eval()
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.USub: op.neg, ast.UAdd: op.pos}
FN = {k: getattr(math, k) for k in "sqrt log log2 log10 exp sin cos tan asin acos atan degrees radians floor ceil gcd hypot".split()} | {"abs": abs, "round": round, "min": min, "max": max, "ln": math.log}
def _power(a, b):
    if abs(b) > 1000 or (abs(a) > 1 and abs(b) * math.log10(abs(a)) > 300): raise ValueError("number too large")
    return a ** b
def _factorial(n):
    if n != int(n) or not 0 <= n <= 170: raise ValueError("factorial needs a whole number from 0 to 170")
    return math.factorial(int(n))
def _ev(n):
    if isinstance(n, ast.Constant) and type(n.value) in (int, float): return n.value
    if isinstance(n, ast.BinOp): a, b = _ev(n.left), _ev(n.right); return _power(a, b) if isinstance(n.op, ast.Pow) else OPS[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp): return OPS[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Name): return {"pi": math.pi, "e": math.e}[n.id]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords: a = [_ev(x) for x in n.args]; return _factorial(*a) if n.func.id == "factorial" else FN[n.func.id](*a)
    raise ValueError("unsupported expression")
def calculator(expression):
    x = str(expression)
    if len(x) > 300: raise ValueError("expression too long")
    t = x.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**").replace("math.", "")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t) if not re.search(r"[a-z]\(", t) else t
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])", r"(\1/100)", t); t = re.sub(r"\)\s*of\s+", ")*", t)
    try: v = _ev(ast.parse(t.strip(), mode="eval").body)
    except (KeyError, SyntaxError, TypeError): raise ValueError(f"cannot calculate {x!r}; use numbers, + - * / ** % and functions such as sqrt(2)")
    if isinstance(v, float): v = float(f"{v:.12g}"); v = int(v) if v.is_integer() and abs(v) < 1e15 else v
    return f"{x} = {v}"

# ---------------------------------------------------------------- date and time
def _zone(name):
    if not name: return local_zone()
    q = name.strip().lower().replace(" ", "_"); z = available_timezones(); by = {x.lower(): x for x in z}
    if q in by: return by[q]
    m = sorted(x for x in z if x.lower().split("/")[-1] == q)
    if m: return m[0]
    alias = {"india": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata", "new_delhi": "Asia/Kolkata", "bangalore": "Asia/Kolkata", "bengaluru": "Asia/Kolkata", "chennai": "Asia/Kolkata", "hyderabad": "Asia/Kolkata", "ist": "Asia/Kolkata", "uk": "Europe/London", "germany": "Europe/Berlin", "france": "Europe/Paris", "china": "Asia/Shanghai", "beijing": "Asia/Shanghai", "san_francisco": "America/Los_Angeles", "seattle": "America/Los_Angeles", "california": "America/Los_Angeles", "washington": "America/New_York", "boston": "America/New_York", "pst": "America/Los_Angeles", "est": "America/New_York", "utc": "UTC", "gmt": "UTC"}
    if q in alias: return alias[q]
    try: return _geo(name)["timezone"]          # any other city: ask the weather service where it is
    except Exception: raise ValueError(f"unknown timezone or city {name!r}")
def date_time(place="", days_from_now=0, date=""):
    now = dt.datetime.now(ZoneInfo(_zone(place))); out = f"Now in {now.tzinfo.key}: {now:%A, %d %B %Y, %H:%M} (UTC{now:%z})"
    if days_from_now: out += f". {int(days_from_now):+d} days is {now.date() + dt.timedelta(days=int(days_from_now)):%A, %d %B %Y}"
    if date:
        d = dt.date.fromisoformat(str(date)); n = (d - now.date()).days
        out += f". {d:%d %B %Y} is a {d:%A}, " + ("today" if n == 0 else f"{n} days from now" if n > 0 else f"{-n} days ago")
    return out

# ---------------------------------------------------------------- public holidays (offline)
def holidays(country="", year=0, month=0):
    import holidays as H
    c = (country or home_country()).strip(); names = {v[0].lower().replace("_", " "): k for k, v in {x[1]: x for x in H.registry.COUNTRIES.values()}.items()}
    c = {"usa": "US", "america": "US", "uk": "GB", "england": "GB", "south korea": "KR", "korea": "KR", "uae": "AE"}.get(c.lower(), names.get(c.lower(), c.upper()))
    if not c: raise ValueError("which country?")
    today = dt.datetime.now(ZoneInfo(local_zone())).date(); y = int(year or today.year)
    try: h = H.country_holidays(c, years=[y] if year or month else [y, y + 1], language="en_US")
    except NotImplementedError: raise ValueError(f"no holiday data for {country!r}; use a country name or two-letter code")
    except Exception: h = H.country_holidays(c, years=[y] if year or month else [y, y + 1])
    d = sorted((k, v) for k, v in h.items() if (not month or k.month == int(month)) and (year or month or k >= today)); d = d if year or month else d[:8]
    return f"Public holidays in {c}" + (f", {y}" + (f"-{int(month):02d}" if month else "") if year or month else ", next ones") + ": " + ("; ".join(f"{k:%a %d %b %Y} {v}" for k, v in d) or "none")

# ---------------------------------------------------------------- weather (Open-Meteo, free, no key)
WMO = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers", 82: "violent showers", 85: "snow showers", 86: "snow showers", 95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"}
def _geo(city):
    name, _, rest = city.partition(","); r = json.loads(fetch("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": name.strip(), "count": 10, "language": "en"}))).get("results") or []
    if not r: raise ValueError(f"no place called {city!r}")
    w = rest.strip().lower(); return next((x for x in r if w and w in (x.get("country", "").lower(), x.get("country_code", "").lower(), x.get("admin1", "").lower())), r[0])
def weather(city="", days=1):
    city = city or SETTINGS["city"]
    if not city: raise ValueError("which city?")
    p = _geo(city); n = max(1, min(int(days or 1), 7))
    j = json.loads(fetch("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({"latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto", "forecast_days": n, "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m", "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"})))
    c, d = j["current"], j["daily"]
    out = f"{p['name']}, {p.get('admin1', '')}, {p.get('country', '')} at {c['time'][-5:]}: {c['temperature_2m']}°C (feels {c['apparent_temperature']}°C), {WMO.get(c['weather_code'], '?')}, humidity {c['relative_humidity_2m']}%, wind {c['wind_speed_10m']} km/h. Forecast: "
    return out + "; ".join(f"{dt.date.fromisoformat(d['time'][i]):%a %d %b} {d['temperature_2m_min'][i]:.0f}-{d['temperature_2m_max'][i]:.0f}°C {WMO.get(d['weather_code'][i], '?')}, rain {d['precipitation_probability_max'][i]}%" for i in range(n))

# ---------------------------------------------------------------- web search
def _clean(t): return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t or ""))).strip()
def _searxng(q):
    r = json.loads(fetch(SETTINGS["searxng"] + "/search?" + urllib.parse.urlencode({"q": q, "format": "json", "safesearch": 1})))
    res = [(_clean(x["title"]), x["url"], _clean(x.get("content"))) for x in r.get("results", [])]
    return [("Direct answer", "", _clean(a.get("answer", "") if isinstance(a, dict) else str(a))) for a in r.get("answers", [])][:1] + res
def _duckduckgo(q):   # official Instant Answer service: facts and definitions, not full web results
    j = json.loads(fetch("https://api.duckduckgo.com/?" + urllib.parse.urlencode({"q": q, "format": "json", "no_html": 1, "skip_disambig": 1})) or "{}"); out = []
    if j.get("Answer") and isinstance(j["Answer"], str): out.append(("Direct answer", "https://duckduckgo.com", _clean(j["Answer"])))
    if j.get("AbstractText"): out.append((j.get("Heading", ""), j.get("AbstractURL", ""), _clean(j["AbstractText"])))
    return out + [(_clean(t["Text"])[:60], t.get("FirstURL", ""), _clean(t["Text"])) for t in j.get("RelatedTopics", []) if "Text" in t][:3]
def _wikipedia(q):
    j = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({"action": "query", "generator": "search", "gsrsearch": q, "gsrlimit": 3, "prop": "extracts", "exintro": 1, "explaintext": 1, "exchars": 300, "exlimit": 3, "format": "json"})))
    return [(p["title"], "https://en.wikipedia.org", _clean(p.get("extract"))) for p in sorted(j.get("query", {}).get("pages", {}).values(), key=lambda p: p["index"])]
def _backup(q):
    r = []
    for f in (_duckduckgo, _wikipedia):
        try: r += f(q)[:3]
        except (OSError, ValueError, KeyError): pass
    return r
def web_search(query):
    errs, q = [], str(query)[:300]; qs = [q]
    if re.search(r"\b(latest|newest|current|currently|recent|last|now|today)\b", q, re.I) and not re.search(r"\b(19|20)\d\d\b", q):
        qs.append(re.sub(r"\b(the|most|latest|newest|current|currently|recent|last|now|today)\b ?", "", q, flags=re.I).strip() + f" {(dt.date.today() - dt.timedelta(days=45)).year}")   # undated questions about the latest thing: also search with the year
    for name, f in (("SearXNG", _searxng), ("DuckDuckGo + Wikipedia", _backup)):
        lists = []
        for x in qs if f is _searxng else qs[:1]:
            try: lists.append(f(x))
            except (OSError, ValueError, RuntimeError, KeyError) as e: errs.append(f"{name}: {e}")
        r, seen = [], set()
        for t in (x for g in itertools.zip_longest(*reversed(lists)) for x in g if x):       # alternate between the searches, dated one first
            if t[1] not in seen or not t[1]: seen.add(t[1]); r.append(t)
        if r:
            web_search.used = name
            return f"Results on {dt.date.today():%d %B %Y}. If these do not state the answer, search again with other words or a year; never fill the gap from memory.\n" + "\n".join(f"{i}. {t[:90]} ({urllib.parse.urlparse(u).netloc}): {s[:260]}" for i, (t, u, s) in enumerate(r[:10], 1))
        if lists: errs.append(f"{name}: no results")
    raise RuntimeError("search failed. " + "; ".join(errs))
web_search.used = ""

S, I = "string", "integer"
TOOLS = {  # name: (function, description, {parameter: (type, description)}, required)
    "web_search": (web_search, "Search the web for news, prices, recent or unfamiliar facts. For the latest or most recent of something, put the year in the query.", {"query": (S, "search words")}, ["query"]),
    "weather": (weather, "Current weather and forecast for a city.", {"city": (S, "city, optionally with country"), "days": (I, "1 to 7")}, ["city"]),
    "calculator": (calculator, "Exact arithmetic. Use for any non-trivial calculation.", {"expression": (S, "e.g. 18% * 2450 or sqrt(2)")}, ["expression"]),
    "date_time": (date_time, "Current time in a place, weekday of a date, or days until a date.", {"place": (S, "city or timezone, empty for here"), "date": (S, "YYYY-MM-DD"), "days_from_now": (I, "offset in days")}, []),
    "holidays": (holidays, "Public holidays of a country. Without year or month: the next ones.", {"country": (S, "name or code, empty for here"), "year": (I, ""), "month": (I, "1 to 12")}, []),
}
def call(name, args):
    """Always returns text for the model, also on errors."""
    if name not in TOOLS: return f"error: no tool named {name}"
    f, _, props, req = TOOLS[name]; a = {k: v for k, v in (args or {}).items() if k in props and v is not None}
    if any(k not in a for k in req) and not (name == "weather" and SETTINGS["city"]): return f"error: missing {', '.join(k for k in req if k not in a)}"
    try: return str(f(**a))
    except Exception as e: return f"error: {e}"[:300]

if __name__ == "__main__":
    for n, a in [("calculator", {"expression": "18% * 2,450"}), ("calculator", {"expression": "sqrt(2)^10 + 17 % 5"}), ("calculator", {"expression": "__import__('os').system('id')"}), ("calculator", {"expression": "9**9**9"}), ("calculator", {"expression": "15% of 80"}), ("date_time", {}), ("date_time", {"place": "Tokyo", "date": "2027-08-15"}), ("date_time", {"place": "Reykjavik", "days_from_now": 45}),
                 ("holidays", {}), ("holidays", {"country": "Germany", "year": 2027, "month": 10}), ("holidays", {"country": "Narnia"}), ("weather", {"city": "Turin", "days": 3}), ("weather", {"city": "Paris, France"}), ("weather", {"city": "Qwxzzy"}), ("web_search", {"query": "Arduino Ventuno Q specifications"}), ("web_search", {"query": "Hawa Mahal"}), ("nope", {})]:
        print(f"{n} {a}\n   -> {call(n, a)}" + (f"   [{web_search.used}]" if n == "web_search" else ""))
