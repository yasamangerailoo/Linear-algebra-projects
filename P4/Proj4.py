import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

try:
    from hazm import Normalizer, word_tokenize
    HAZM_AVAILABLE = True
except ImportError:
    HAZM_AVAILABLE = False

from gensim.models import Word2Vec

html_parts = []


def log(text):
    html_parts.append(text)


STOPWORDS = {
    "و", "در", "به", "از", "که", "این", "را", "با", "برای", "است", "یک", "یکی",
    "بر", "تا", "هم", "نیز", "ولی", "اگر", "آن", "ها", "های", "شود", "شد", "بود",
    "خواهد", "دارد", "دارند", "کند", "کنند", "می", "نمی", "اش", "ات", "شان",
    "هر", "همه", "بین", "روی", "زیر", "نزد", "پیش", "بعد", "قبل", "دیگر",
    "چند", "چه", "کدام", "هیچ", "فقط", "همچنین", "البته", "اما", "چون", "چرا",
    "او", "ما", "شما", "آنها", "ایشان", "خود", "باشد", "باشند", "شوند",
    "کرد", "کردند", "کرده", "بودند", "هستند",
}

CORPUS_FILE = None

sentences_raw = [


"هوش مصنوعی در سال‌های اخیر پیشرفت زیادی داشته است.",
"یادگیری ماشین یکی از شاخه‌های اصلی هوش مصنوعی است.",
"شبکه‌های عصبی عمیق در پردازش تصویر و متن کاربرد فراوانی دارند.",
"الگوریتم‌های یادگیری عمیق نیازمند داده‌های زیادی برای آموزش هستند.",
"پردازش زبان طبیعی به کامپیوترها کمک می‌کند متن انسانی را بفهمند.",
"بینایی ماشین به کامپیوتر اجازه می‌دهد تصاویر را تحلیل کند.",
"مدل‌های زبانی بزرگ در سال‌های اخیر توجه زیادی جلب کرده‌اند.",
"داده‌کاوی به کشف الگوهای پنهان در داده‌ها کمک می‌کند.",
"رباتیک با ترکیب مکانیک و هوش مصنوعی پیشرفت کرده است.",
"طبقه‌بندی متن یکی از کاربردهای رایج یادگیری ماشین است.",
"چت‌بات‌ها با هوش مصنوعی پاسخ تولید می‌کنند.",
"مدل‌های زبانی متن تولید می‌کنند.",
"شبکه عصبی برای یادگیری استفاده می‌شود.",
"داده‌های آموزشی کیفیت مدل را افزایش می‌دهند.",
"تشخیص چهره با هوش مصنوعی انجام می‌شود.",
"خودروهای خودران از هوش مصنوعی استفاده می‌کنند.",
"الگوریتم‌ها از داده آموزش می‌بینند.",
"مدل‌های یادگیری ماشین قابل بهبود هستند.",
"هوش مصنوعی در پزشکی کاربرد دارد.",
"سیستم‌های پیشنهاددهنده بسیار رایج هستند.",
"بینایی ماشین تصاویر را پردازش می‌کند.",
"یادگیری تقویتی در رباتیک استفاده می‌شود.",
"مدل‌های عمیق دقت بالایی دارند.",
"تحلیل متن یکی از کاربردهای هوش مصنوعی است.",
"داده‌های بیشتر باعث بهبود مدل می‌شوند.",


"تیم ملی فوتبال ایران در مسابقات جام جهانی شرکت کرد.",
"فوتبال محبوب‌ترین ورزش در بسیاری از کشورهای جهان است.",
"والیبال ایران در آسیا جایگاه خوبی دارد.",
"کشتی یکی از ورزش‌های باستانی و پرافتخار ایران است.",
"ورزشکاران برای موفقیت در مسابقات باید تمرین منظم داشته باشند.",
"بسکتبال در سال‌های اخیر طرفداران بیشتری در ایران پیدا کرده است.",
"دو و میدانی یکی از قدیمی‌ترین رشته‌های ورزشی جهان است.",
"شنا برای سلامت قلب و عضلات بسیار مفید است.",
"مربیان ورزشی نقش مهمی در موفقیت تیم‌ها دارند.",
"المپیک هر چهار سال یک‌بار برگزار می‌شود.",
"فوتبالیست‌ها هر روز تمرین می‌کنند.",
"دویدن باعث افزایش آمادگی بدن می‌شود.",
"تمرین منظم عملکرد ورزشکار را بهتر می‌کند.",
"والیبال یک ورزش گروهی است.",
"بسکتبال نیاز به سرعت دارد.",
"شنا استقامت بدن را افزایش می‌دهد.",
"دوچرخه‌سواری برای سلامت مفید است.",
"ورزش منظم خطر بیماری را کاهش می‌دهد.",
"بازیکنان برای مسابقه آماده می‌شوند.",
"کاپیتان تیم بازیکنان را هدایت می‌کند.",
"ورزش باعث افزایش انرژی می‌شود.",
"مسابقات جهانی هر سال برگزار می‌شوند.",
"تنیس به دقت نیاز دارد.",
"فوتبال میلیون‌ها هوادار دارد.",
"تمرین روزانه باعث پیشرفت ورزشکار می‌شود.",

# ---------------- طبیعت (25) ----------------
"بارش باران در فصل پاییز طبیعت را زیباتر می‌کند.",
"تغییرات آب‌وهوایی یکی از چالش‌های بزرگ جهان امروز است.",
"کوهستان‌های ایران در فصل زمستان پوشیده از برف می‌شوند.",
"جنگل‌های شمال ایران دارای تنوع زیستی بالایی هستند.",
"خشک‌سالی در بسیاری از مناطق کشور باعث کمبود آب شده است.",
"دریاچه‌های ایران در سال‌های اخیر با کاهش آب مواجه شده‌اند.",
"گرمایش زمین باعث ذوب شدن یخچال‌های طبیعی می‌شود.",
"تنوع زیستی برای حفظ تعادل اکوسیستم ضروری است.",
"کویرهای ایران از جاذبه‌های طبیعی خاص کشور هستند.",
"باد و طوفان از پدیده‌های رایج فصل بهار در برخی مناطق هستند.",
"رودخانه‌ها منابع مهم آب هستند.",
"درختان هوا را پاک‌تر می‌کنند.",
"جنگل‌ها زیستگاه جانوران هستند.",
"باران باعث رشد گیاهان می‌شود.",
"خورشید منبع اصلی انرژی زمین است.",
"پرندگان در جنگل زندگی می‌کنند.",
"گل‌ها در بهار شکوفه می‌دهند.",
"اقیانوس‌ها بخش بزرگی از زمین را پوشانده‌اند.",
"آلودگی هوا برای محیط زیست مضر است.",
"حفاظت از طبیعت ضروری است.",
"گیاهان اکسیژن تولید می‌کنند.",
"رعد و برق هنگام طوفان دیده می‌شود.",
"برف کوهستان را سفید می‌کند.",
"دریا زیستگاه آبزیان است.",
"زمین به مراقبت نیاز دارد.",


"آش رشته یکی از غذاهای سنتی و محبوب ایرانی است.",
"برنج ایرانی به دلیل عطر و طعم خاص خود معروف است.",
"کباب کوبیده یکی از پرطرفدارترین غذاهای رستوران‌های ایرانی است.",
"استفاده از زعفران طعم و رنگ خاصی به غذا می‌دهد.",
"آشپزی ایرانی ترکیبی از طعم‌های شیرین و ترش است.",
"فسنجان با گردو و رب انار تهیه می‌شود.",
"سبزی پلو با ماهی یکی از غذاهای مخصوص عید نوروز است.",
"دیزی یک غذای سنتی و پرطرفدار در ایران است.",
"شیرینی‌های سنتی ایرانی معمولاً با گلاب و هل طعم‌دار می‌شوند.",
"چای همراه همیشگی وعده‌های غذایی ایرانیان است.",
"سوپ غذای مناسبی برای زمستان است.",
"نان تازه عطر خوبی دارد.",
"ماست کنار غذا سرو می‌شود.",
"سالاد غذای سالمی است.",
"میوه‌ها سرشار از ویتامین هستند.",
"پنیر در صبحانه مصرف می‌شود.",
"آبمیوه طبیعی سالم است.",
"پیتزا غذای محبوبی است.",
"ماکارونی غذای پرطرفداری است.",
"خورشت قورمه سبزی غذای ایرانی است.",
"خرما انرژی زیادی دارد.",
"عسل یک ماده غذایی مفید است.",
"سبزیجات برای بدن مفید هستند.",
"آجیل میان‌وعده سالمی است.",
"شیر منبع خوب کلسیم است.",
]
if CORPUS_FILE:
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        sentences_raw = [line.strip() for line in f if line.strip()]

TOPIC_NAMES = ["هوش مصنوعی", "ورزش", "طبیعت", "غذا"]
n_topics = len(TOPIC_NAMES)
sentences_per_topic = len(sentences_raw) // n_topics
groups = [
    list(range(t * sentences_per_topic, (t + 1) * sentences_per_topic))
    for t in range(n_topics)
]
reference_indices = [g[len(g) // 2] for g in groups]

log(f"<h2>دیتاست</h2><p>تعداد جملات: {len(sentences_raw)} در {n_topics} موضوع "
    f"({', '.join(TOPIC_NAMES)}), هر موضوع {sentences_per_topic} جمله</p>")


def preprocess(text: str):
    if HAZM_AVAILABLE:
        normalizer = Normalizer()
        text = normalizer.normalize(text)
        tokens = word_tokenize(text)
    else:
        for ch in "،.؛:؟!":
            text = text.replace(ch, " ")
        tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS]


tokenized_sentences = [preprocess(s) for s in sentences_raw]
sentences_joined = [" ".join(tok) for tok in tokenized_sentences]


def sentence_embedding(tokens, vector_lookup, dim):
    vectors = [vector_lookup[t] for t in tokens if t in vector_lookup]
    if not vectors:
        return np.zeros(dim)
    return np.mean(vectors, axis=0)


def build_ppmi_matrix(tok_sentences, window=2):
    vocab = sorted(set(w for s in tok_sentences for w in s))
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    cooc = np.zeros((V, V))
    for s in tok_sentences:
        for i, w in enumerate(s):
            wi = idx[w]
            start, end = max(0, i - window), min(len(s), i + window + 1)
            for j in range(start, end):
                if j != i:
                    cooc[wi, idx[s[j]]] += 1
    total = cooc.sum()
    word_totals = cooc.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_ij = cooc / total
        p_i = (word_totals / total).reshape(-1, 1)
        p_j = (word_totals / total).reshape(1, -1)
        denom = p_i * p_j
        ratio = np.divide(p_ij, denom, out=np.zeros_like(p_ij), where=denom > 0)
        ppmi = np.log(ratio, out=np.zeros_like(ratio), where=ratio > 0)
    ppmi[ppmi < 0] = 0
    return vocab, idx, ppmi


def build_matrices(seed):
    tfidf_vectorizer = TfidfVectorizer(tokenizer=lambda x: x.split(), lowercase=False, token_pattern=None)
    X_tfidf = tfidf_vectorizer.fit_transform(sentences_joined).toarray()

    w2v_model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=30,
        window=3,
        min_count=1,
        sg=1,
        epochs=300,
        seed=seed,
    )
    X_w2v = np.array([
        sentence_embedding(tok, w2v_model.wv, w2v_model.vector_size)
        for tok in tokenized_sentences
    ])

    vocab, idx, ppmi = build_ppmi_matrix(tokenized_sentences, window=2)
    ppmi_lookup = {w: ppmi[i] for w, i in idx.items()}
    X_ppmi = np.array([
        sentence_embedding(tok, ppmi_lookup, ppmi.shape[1])
        for tok in tokenized_sentences
    ])

    return X_tfidf, X_w2v, X_ppmi


def reduce_svd(X, n_components, seed):
    n = min(n_components, X.shape[1] - 1) if X.shape[1] > 1 else 1
    svd = TruncatedSVD(n_components=n, random_state=seed)
    return svd.fit_transform(X), svd.explained_variance_ratio_.sum()


def average_within(sim, groups):
    vals = [sim[i][j] for g in groups for i in g for j in g if i != j]
    return float(np.mean(vals))


def average_between(sim, groups):
    vals = []
    for gi, g1 in enumerate(groups):
        for gj, g2 in enumerate(groups):
            if gi < gj:
                vals += [sim[i][j] for i in g1 for j in g2]
    return float(np.mean(vals))


def gap_score(X, groups):
    sim = cosine_similarity(X)
    return average_within(sim, groups) - average_between(sim, groups)


def top_similar_html(sim, idx, k=3):
    scores = sorted(
        [(j, s) for j, s in enumerate(sim[idx]) if j != idx],
        key=lambda x: -x[1],
    )[:k]
    rows = "".join(f"<tr><td>{sc:.3f}</td><td>{sentences_raw[j]}</td></tr>" for j, sc in scores)
    return f"<table><tr><th>شباهت</th><th>جمله</th></tr>{rows}</table>"



MAIN_SEED = 42
X_tfidf, X_w2v, X_ppmi = build_matrices(MAIN_SEED)

log("<h2>ساخت ماتریس‌ها (سه روش)</h2>")
log(f"<p>TF-IDF: {X_tfidf.shape} | Word2Vec: {X_w2v.shape} | PPMI (امبدینگ دلخواه): {X_ppmi.shape}</p>")

N_COMPONENTS = 10
X_tfidf_r, var_tfidf = reduce_svd(X_tfidf, N_COMPONENTS, MAIN_SEED)
X_w2v_r, var_w2v = reduce_svd(X_w2v, N_COMPONENTS, MAIN_SEED)
X_ppmi_r, var_ppmi = reduce_svd(X_ppmi, N_COMPONENTS, MAIN_SEED)

log("<h2>کاهش بعد با SVD (بخش الف)</h2>")
log(
    f"<p>TF-IDF: {X_tfidf_r.shape} (واریانس {var_tfidf*100:.1f}%) | "
    f"Word2Vec: {X_w2v_r.shape} (واریانس {var_w2v*100:.1f}%) | "
    f"PPMI: {X_ppmi_r.shape} (واریانس {var_ppmi*100:.1f}%)</p>"
)

sim_after = {
    "TF-IDF": cosine_similarity(X_tfidf_r),
    "Word2Vec": cosine_similarity(X_w2v_r),
    "PPMI": cosine_similarity(X_ppmi_r),
}

log("<h2>شباهت معنایی برای جملات مرجع از موضوعات مختلف (بخش ب)</h2>")

for topic_name, idx in zip(TOPIC_NAMES, reference_indices):
    log(f"<h3>موضوع: {topic_name} | جمله مرجع: {sentences_raw[idx]}</h3>")
    row_html = "<div style='display:flex; gap:20px; flex-wrap:wrap;'>"
    for method in ["TF-IDF", "Word2Vec", "PPMI"]:
        row_html += f"<div><b>{method}</b>{top_similar_html(sim_after[method], idx)}</div>"
    row_html += "</div>"
    log(row_html)

log("<h2>ارزیابی کمّی (اجرای تکی با seed=42)</h2>")
rows = ""
for label, X in [
    ("TF-IDF (قبل از SVD)", X_tfidf), ("TF-IDF (بعد از SVD)", X_tfidf_r),
    ("Word2Vec (قبل از SVD)", X_w2v), ("Word2Vec (بعد از SVD)", X_w2v_r),
    ("PPMI (قبل از SVD)", X_ppmi), ("PPMI (بعد از SVD)", X_ppmi_r),
]:
    g = gap_score(X, groups)
    rows += f"<tr><td>{label}</td><td>{g:.3f}</td></tr>"
log(f"<table><tr><th>روش</th><th>فاصله (gap)</th></tr>{rows}</table>")


# ---------- اجرای چندباره برای بررسی پایداری ----------
log("<h2>پایداری نتایج در چند اجرا (seedهای مختلف)</h2>")
SEEDS = [1, 2, 3, 4, 5]
gap_records = {name: [] for name in [
    "TF-IDF (قبل از SVD)", "TF-IDF (بعد از SVD)",
    "Word2Vec (قبل از SVD)", "Word2Vec (بعد از SVD)",
    "PPMI (قبل از SVD)", "PPMI (بعد از SVD)",
]}

for seed in SEEDS:
    Xt, Xw, Xp = build_matrices(seed)
    Xt_r, _ = reduce_svd(Xt, N_COMPONENTS, seed)
    Xw_r, _ = reduce_svd(Xw, N_COMPONENTS, seed)
    Xp_r, _ = reduce_svd(Xp, N_COMPONENTS, seed)

    gap_records["TF-IDF (قبل از SVD)"].append(gap_score(Xt, groups))
    gap_records["TF-IDF (بعد از SVD)"].append(gap_score(Xt_r, groups))
    gap_records["Word2Vec (قبل از SVD)"].append(gap_score(Xw, groups))
    gap_records["Word2Vec (بعد از SVD)"].append(gap_score(Xw_r, groups))
    gap_records["PPMI (قبل از SVD)"].append(gap_score(Xp, groups))
    gap_records["PPMI (بعد از SVD)"].append(gap_score(Xp_r, groups))

rows = ""
avg_gap = {}
for name, vals in gap_records.items():
    mean_v, std_v = float(np.mean(vals)), float(np.std(vals))
    avg_gap[name] = mean_v
    rows += f"<tr><td>{name}</td><td>{mean_v:.3f}</td><td>{std_v:.3f}</td></tr>"

log(
    f"<p>تعداد اجراها: {len(SEEDS)} (seedهای {SEEDS})</p>"
    f"<table><tr><th>روش</th><th>میانگین gap</th><th>انحراف معیار</th></tr>{rows}</table>"
)

best_method = max(avg_gap, key=avg_gap.get)
log(f"<p><b>بهترین روش بر اساس میانگین چند اجرا: {best_method}</b></p>")

html_page = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8">
<title>گزارش پروژه ۴</title>
<style>
body {{ font-family: Tahoma, sans-serif; margin: 30px; max-width: 1000px; }}
table {{ border-collapse: collapse; margin-bottom: 15px; }}
td, th {{ border: 1px solid #999; padding: 6px 10px; text-align: right; }}
h2 {{ border-bottom: 2px solid #333; padding-bottom: 4px; margin-top: 35px; }}
h3 {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<h1>گزارش پروژه ۴ - TF-IDF, Word2Vec, PPMI, SVD</h1>
{''.join(html_parts)}
</body>
</html>
"""

with open("report.html", "w", encoding="utf-8") as f:
    f.write(html_page)

print("گزارش در فایل report.html ذخیره شد.")