import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime

import pandas as pd
import tkinter as tk

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer, cosine_similarity = None, None

try:
    import winsound
except Exception:
    winsound = None


def jload(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def jsave(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def s(text):
    text = str(text)
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(enc, errors="ignore").decode(enc, errors="ignore")


def beep():
    if winsound:
        try:
            winsound.Beep(1100, 90)
            return winsound.Beep(1300, 90)
        except Exception:
            pass
    print("\a", end="")


class Recommender:
    def __init__(self, config_path="config.json"):
        self.cfg = jload(config_path, {})
        self.paths = self.cfg["paths"]
        self.weights = self.cfg["weights"]
        self.tags = self.cfg["tags"]
        self.keywords = self.cfg["keywords"]
        self.country_aliases = self.cfg["country_aliases"]
        self.top_k = int(self.cfg.get("default_top_k", 5))

        self.df = self._load_df()
        self.reviews = jload(self.paths["reviews"], {})
        self.history = jload(self.paths["query_history"], {"all_queries": [], "users": {}})
        self.user_tokens = self._build_user_tokens()
        self.vec, self.mx = self._build_tfidf()

    def _load_df(self):
        df = pd.read_csv(self.paths["dataset"])
        nums = ["Global Rank", "Subscribers", "Total Views", "Total Videos", "Views per Subscriber", "Views per Video", "Subscribers (M)", "Views (B)"]
        for c in nums:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        for c in ["Channel Name", "Description", "Country", "Tier"]:
            df[c] = df[c].fillna("").astype(str)
        df["text"] = df["Channel Name"] + " " + df["Description"] + " " + df["Country"] + " " + df["Tier"]
        df["power"] = df["Subscribers"] * 0.45 + df["Total Views"] * 0.000002 + df["Views (B)"] * 20
        df["speed"] = df["Views per Video"] * 0.65 + df["Views per Subscriber"] * 0.35
        df["survival"] = df["Total Videos"] * 0.7 + (1 / (df["Global Rank"] + 1)) * 5000
        df["smart"] = df["Views per Subscriber"] * 0.7 + df["Subscribers (M)"] * 0.3
        low_desc, low_name = df["Description"].str.lower(), df["Channel Name"].str.lower()
        for tag, rgx in self.tags.items():
            df[f"tag_{tag}"] = (low_desc.str.contains(rgx, regex=True) | low_name.str.contains(tag, regex=False)).astype(int)
        return df

    def _build_tfidf(self):
        if not TfidfVectorizer or not cosine_similarity:
            return None, None
        vec = TfidfVectorizer(max_features=3000, stop_words="english")
        return vec, vec.fit_transform(self.df["text"])

    def _build_user_tokens(self):
        tokens = {}
        for uid, data in self.history.get("users", {}).items():
            bag = {}
            for q in data.get("queries", []):
                for t in self._extract_tokens(q):
                    bag[t] = bag.get(t, 0) + 1
            tokens[uid] = bag
        return tokens

    def _extract_tokens(self, q):
        q = q.lower()
        vocab = set(sum([v if isinstance(v, list) else [v] for v in self.keywords.values()], []))
        return [x for x in vocab if x in q]

    def _add_query(self, uid, q):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history["all_queries"].append({"user_id": uid, "query": q, "dt": now})
        self.history["users"].setdefault(uid, {"queries": []})["queries"].append(q)
        for t in self._extract_tokens(q):
            self.user_tokens.setdefault(uid, {})
            self.user_tokens[uid][t] = self.user_tokens[uid].get(t, 0) + 1
        jsave(self.paths["query_history"], self.history)

    def _tfidf_scores(self, q):
        if self.vec is None:
            return [0.0] * len(self.df)
        return (cosine_similarity(self.vec.transform([q]), self.mx)[0] * 100).tolist()

    def _rule_score(self, row, q, uid):
        q = q.lower()
        sc = 0.0
        metric_keys = ["power", "speed", "survival", "smart"]
        for k, c in self.country_aliases.items():
            if k in q and row["Country"].lower() == c.lower():
                sc += self.weights["country_match"]
        for metric in metric_keys:
            aliases = self.keywords.get(metric, [])
            if any(x in q for x in aliases):
                v = row[metric] / max(1, self.weights["metric_scale"][metric])
                sc += min(self.weights["keyword_max"][metric], v)
        for tag in self.tags:
            if any(x in q for x in self.keywords.get(tag, [])) and int(row[f"tag_{tag}"]) == 1:
                sc += self.weights["tag_match"]
        n = row["Channel Name"].lower()
        if n in q:
            sc += self.weights["name_full"]
        elif any(t in n for t in q.split() if len(t) > 3):
            sc += self.weights["name_partial"]
        for t, cnt in self.user_tokens.get(uid, {}).items():
            if t in q:
                sc += min(self.weights["personalization_cap"], cnt * self.weights["personalization_step"])
        return sc

    def recommend(self, uid, q, method="hybrid", top_k=None):
        q = q.strip()
        if not q:
            return "Пустой запрос."
        self._add_query(uid, q)
        tfidf = self._tfidf_scores(q)
        top_k = top_k or self.top_k
        pairs = []
        for i, row in self.df.iterrows():
            r = self._rule_score(row, q, uid)
            t = tfidf[i]
            total = r if method == "rules" else t if method == "tfidf" else self.weights["hybrid_rules"] * r + self.weights["hybrid_tfidf"] * t
            pairs.append((total, row))
        pairs.sort(key=lambda x: x[0], reverse=True)
        best = pairs[:top_k]
        if not best:
            return "Ничего не найдено."
        mx = max(best[0][0], 1.0)
        out = [f"Топ-{top_k} | метод={method} | запрос='{q}'"]
        for i, (score, row) in enumerate(best, 1):
            pct = min(100, score / mx * 100)
            out.append(f"{i}. {s(row['Channel Name'])} | Country={s(row['Country'])} | Tier={s(row['Tier'])} | Subs={int(row['Subscribers'])} | Videos={int(row['Total Videos'])} | Совм={pct:.1f}%")
        beep()
        return "\n".join(out)

    def recommend_brief(self, uid, q):
        full = self.recommend(uid, q, "hybrid", top_k=5).splitlines()
        if len(full) < 2:
            return "Не удалось подобрать канал."
        top1 = full[1]
        return "Самый рекомендованный канал по вашему запросу:\n" + top1 + "\n\nТоп-5:\n" + "\n".join(full[1:6])

    def compare(self, uid, q):
        return "\n" + ("\n" + "-" * 60 + "\n").join([self.recommend(uid, q, m, 3) for m in ["rules", "tfidf", "hybrid"]])

    def by_name(self, text, top_k=10):
        m = self.df[self.df["Channel Name"].str.lower().str.contains(re.escape(text.lower()), regex=True)]
        if m.empty:
            return "По имени ничего не найдено."
        return "\n".join(["Найдено:"] + [f"- {s(r['Channel Name'])} | Country={s(r['Country'])} | Subs={int(r['Subscribers'])}" for _, r in m.head(top_k).iterrows()])

    def weak(self, k=5):
        t = self.df.copy()
        t["weak"] = t["Subscribers"] * 0.45 + t["Total Views"] * 0.000002 + t["Views per Video"] * 0.2 + t["Total Videos"] * 0.35
        t = t.nsmallest(k, "weak")
        return "\n".join([f"Топ-{k} слабых:"] + [f"{i}. {s(r['Channel Name'])} | weak={r['weak']:.2f}" for i, (_, r) in enumerate(t.iterrows(), 1)])

    def weakest_by_metric(self, metric_text):
        q = metric_text.lower()
        metric_map = {
            "просмотр": "Total Views",
            "views": "Total Views",
            "подпис": "Subscribers",
            "subs": "Subscribers",
            "видео": "Total Videos",
            "ролик": "Total Videos",
            "rank": "Global Rank",
            "рейтинг": "Global Rank",
        }
        col = "Total Views"
        for key, val in metric_map.items():
            if key in q:
                col = val
                break
        t = self.df.nsmallest(1, col).iloc[0]
        return (
            f"Самый слабый канал по метрике {col}:\n"
            f"- {s(t['Channel Name'])} | Country={s(t['Country'])} | "
            f"{col}={float(t[col]):.2f} | Subs={int(t['Subscribers'])} | Videos={int(t['Total Videos'])}"
        )

    def by_range(self, metric, lo, hi, top_k=10):
        cols = {
            "subscribers": "Subscribers",
            "подписчики": "Subscribers",
            "подписки": "Subscribers",
            "subs": "Subscribers",
            "views": "Total Views",
            "просмотры": "Total Views",
            "просмотры_всего": "Total Views",
            "videos": "Total Videos",
            "видео": "Total Videos",
            "ролики": "Total Videos",
            "vps": "Views per Subscriber",
            "просмотры_на_подписчика": "Views per Subscriber",
            "vpv": "Views per Video",
            "просмотры_на_видео": "Views per Video",
            "rank": "Global Rank",
            "рейтинг": "Global Rank",
            "место": "Global Rank",
        }
        col = cols.get(metric.lower())
        if not col:
            return (
                "Метрика не распознана.\n"
                "Доступно: subscribers(подписчики), views(просмотры), videos(видео),\n"
                "vps(просмотры_на_подписчика), vpv(просмотры_на_видео), rank(рейтинг)"
            )
        lo, hi = (lo, hi) if lo <= hi else (hi, lo)
        t = self.df[(self.df[col] >= lo) & (self.df[col] <= hi)].sort_values(col, ascending=False)
        if t.empty:
            return "Диапазон пуст."
        return "\n".join([f"По диапазону {metric} [{lo},{hi}]:"] + [f"- {s(r['Channel Name'])} | {col}={r[col]:.2f}" for _, r in t.head(top_k).iterrows()])

    def add_review(self, channel, score, text):
        score = max(1, min(5, int(score)))
        self.reviews.setdefault(channel, []).append({"score": score, "text": text})
        jsave(self.paths["reviews"], self.reviews)
        return f"OK: отзыв сохранен ({score}/5)."

    def review_stats(self):
        if not self.reviews:
            return "Отзывов нет."
        rows = []
        for ch, vals in self.reviews.items():
            rows.append((sum(v["score"] for v in vals) / len(vals), len(vals), ch))
        rows.sort(reverse=True)
        return "\n".join(["Отзывы (топ-10):"] + [f"- {s(ch)}: avg={a:.2f}, n={n}" for a, n, ch in rows[:10]])

    def best_reviewed(self):
        if not self.reviews:
            return "Отзывов пока нет. Добавьте: отзыв <канал> <оценка> <текст>"
        rows = []
        for ch, vals in self.reviews.items():
            avg = sum(v["score"] for v in vals) / len(vals)
            rows.append((avg, len(vals), ch, vals[-1]["text"]))
        rows.sort(reverse=True)
        avg, n, ch, sample = rows[0]
        return (
            "Самый высокий рейтинг по отзывам:\n"
            f"- Канал: {s(ch)}\n"
            f"- Средняя оценка: {avg:.2f} (отзывов: {n})\n"
            f"- Последний отзыв: {s(sample)}"
        )

    def qstats(self):
        q = self.history.get("all_queries", [])
        users = self.history.get("users", {})
        lines = [f"Всего запросов: {len(q)}", f"Пользователей: {len(users)}", "Последние 5:"]
        for x in q[-5:]:
            lines.append(f"- [{x['dt']}] {x['user_id']}: {x['query']}")
        return "\n".join(lines)

    def help(self):
        return (
            "\nКоманды:\n"
            " rec <текст>\n rec_rules <текст>\n rec_tfidf <текст>\n compare <текст>\n"
            " name <часть>\n weak [k]\n range <metric> <min> <max>\n"
            " review <канал> <оценка> <текст>\n review_stats\n qstats\n"
            " telegram (запуск бота)\n gui (оконный режим)\n help\n exit\n"
            "\nРусские аналоги:\n"
            " рекомендовать <текст>, рекомендовать_правила <текст>, рекомендовать_tfidf <текст>\n"
            " сравнить <текст>, имя <часть>, слабые [k], диапазон <метрика> <мин> <макс>\n"
            " отзыв <канал> <оценка> <текст>, статистика, статистика_отзывов, помощь, выход\n"
            "\nПримеры на русском:\n"
            " диапазон подписчики 1000000 5000000\n"
            " диапазон просмотры 10000000 50000000\n"
            " диапазон видео 100 1000\n"
            " диапазон рейтинг 1 100\n"
        )


def handle_command(app, uid, raw):
    cmd = raw.lower().strip()
    if not cmd:
        return "Введите команду."
    if cmd in ("exit", "выход"):
        return "__EXIT__"
    if cmd in ("help", "помощь"):
        return app.help()
    if cmd in ("qstats", "статистика"):
        return app.qstats()
    if cmd in ("review_stats", "статистика_отзывов"):
        return app.review_stats()
    if cmd == "telegram":
        return "__TELEGRAM__"
    if ("слаб" in cmd or "миним" in cmd or "низк" in cmd) and ("канал" in cmd or "просмотр" in cmd or "подпис" in cmd or "видео" in cmd):
        return app.weakest_by_metric(cmd)

    if cmd.startswith("name ") or cmd.startswith("имя "):
        return app.by_name(raw.split(" ", 1)[1].strip())
    if cmd.startswith("weak") or cmd.startswith("слабые"):
        p = raw.split()
        return app.weak(int(p[1])) if len(p) > 1 and p[1].isdigit() else app.weak()
    if cmd.startswith("range ") or cmd.startswith("диапазон "):
        p = raw.split()
        if len(p) != 4:
            return "Формат: диапазон <метрика> <мин> <макс>"
        try:
            return app.by_range(p[1], float(p[2]), float(p[3]))
        except ValueError:
            return "min/max должны быть числами."
    if cmd.startswith("review ") or cmd.startswith("отзыв "):
        payload = raw.split(" ", 1)[1]

        parts = payload.split()
        if len(parts) >= 3 and parts[1].isdigit():
            channel = parts[0].strip()
            score = parts[1].strip()
            text = " ".join(parts[2:]).strip()
            return app.add_review(channel, score, text)
        return "Формат: отзыв <канал> <оценка> <текст>"
    if "отзыв" in cmd and ("сам" in cmd or "луч" in cmd or "крут" in cmd or "рейтинг" in cmd):
        return app.best_reviewed()
    if cmd.startswith("compare ") or cmd.startswith("сравнить "):
        return app.compare(uid, raw.split(" ", 1)[1].strip())
    if cmd.startswith("rec_rules ") or cmd.startswith("рекомендовать_правила "):
        return app.recommend(uid, raw.split(" ", 1)[1].strip(), "rules")
    if cmd.startswith("rec_tfidf ") or cmd.startswith("рекомендовать_tfidf "):
        return app.recommend(uid, raw.split(" ", 1)[1].strip(), "tfidf")
    if cmd.startswith("rec ") or cmd.startswith("рекомендовать "):
        return app.recommend(uid, raw.split(" ", 1)[1].strip(), "hybrid")
    return app.recommend_brief(uid, raw)


def run_telegram(app):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return print("TELEGRAM_BOT_TOKEN не задан.")
    try:
        from telegram import Update
        from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters
    except Exception as e:
        return print(f"python-telegram-bot не установлен: {e}")

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Привет! Пиши запрос, например: умный музыкальный канал из сша")

    async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
        txt = update.message.text.strip()
        uid = str(update.effective_user.id)
        if txt.startswith("/name "):
            ans = app.by_name(txt[6:].strip())
        elif txt.startswith("/weak"):
            p = txt.split()
            ans = app.weak(int(p[1])) if len(p) > 1 and p[1].isdigit() else app.weak()
        elif txt.startswith("/range "):
            p = txt.split()
            if len(p) != 4:
                ans = "Формат: /range metric min max"
            else:
                try:
                    ans = app.by_range(p[1], float(p[2]), float(p[3]))
                except ValueError:
                    ans = "min/max должны быть числами"
        else:
            ans = app.recommend(uid, txt)
        await update.message.reply_text(ans[:3900])

    tg = Application.builder().token(token).build()
    tg.add_handler(CommandHandler("start", start))
    tg.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    # Быстрая проверка токена/HTTPS до запуска long-polling.
    try:
        url = f"https://api.telegram.org/bot{token}/getMe"
        with urllib.request.urlopen(url, timeout=20) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
        if '"ok":true' not in body.replace(" ", ""):
            print("Ошибка: Telegram вернул некорректный ответ getMe. Проверьте токен.")
            return
    except urllib.error.URLError as e:
        print(f"Ошибка сети до Telegram API: {e}")
        return
    except Exception as e:
        print(f"Ошибка проверки getMe: {e}")
        return

    print("Telegram bot started...")
    try:
        tg.run_polling(
            close_loop=False,
            bootstrap_retries=5,
        )
    except Exception as e:
        print(f"Ошибка запуска Telegram: {e}")
        print("Проверьте интернет/доступ к api.telegram.org и корректность токена.")


def run_gui(app):
    root = tk.Tk()
    root.title("YouTube Recommender (task2)")
    root.geometry("900x620")

    tk.Label(
        root,
        text="Команды: рекомендовать <запрос: умный/быстрый/сильный>, имя ..., диапазон ..., отзыв ..., статистика, слабые",
        fg="gray",
        font=("Arial", 9),
    ).pack(pady=6)

    frame = tk.Frame(root)
    frame.pack(fill=tk.X, padx=10)
    entry = tk.Entry(frame, font=("Arial", 11))
    entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

    text_area = tk.Text(root, font=("Consolas", 10))
    text_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def on_submit():
        raw = entry.get().strip()
        if not raw:
            return
        ans = handle_command(app, "gui_user", raw)
        if ans == "__EXIT__":
            root.destroy()
            return
        if ans == "__TELEGRAM__":
            ans = "Запуск Telegram..."
            run_telegram(app)
            return
        text_area.delete(1.0, tk.END)
        text_area.insert(tk.END, ans)

    tk.Button(frame, text="Выполнить", command=on_submit).pack(side=tk.LEFT, padx=6)
    entry.bind("<Return>", lambda _e: on_submit())
    root.mainloop()


if __name__ == "__main__":
    app = Recommender("config.json")
    if "--telegram" in sys.argv:
        run_telegram(app)
    else:
        run_gui(app)