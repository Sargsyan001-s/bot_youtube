import pandas as pd
import tkinter as tk
from tkinter import messagebox
import random
import sys

try:
    df = pd.read_csv("Pokemon.csv")
except FileNotFoundError:
    print("Ошибка: Файл 'Pokemon.csv' не найден!")
    sys.exit()


reviews_db = {} 

def calculate_score(row, query_words):
    score = 0
    types = [str(row['type1']).lower(), str(row['type2']).lower() if pd.notna(row['type2']) else '']
    
   
    if any(w in query_words for w in ['огонь', 'fire']): 
        if 'fire' in types: score += 50
    if any(w in query_words for w in ['вода', 'water']): 
        if 'water' in types: score += 50
    if any(w in query_words for w in ['трава', 'grass']): 
        if 'grass' in types: score += 50
    if any(w in query_words for w in ['электричество', 'electric']): 
        if 'electric' in types: score += 50
    if any(w in query_words for w in ['псих', 'psychic']): 
        if 'psychic' in types: score += 50
    if any(w in query_words for w in ['дракон', 'dragon']): 
        if 'dragon' in types: score += 60

    if any(w in query_words for w in ['сильный', 'strong']): 
        score += row['attack'] * 0.5
    if any(w in query_words for w in ['быстрый', 'fast']): 
        score += row['speed'] * 0.6
    if any(w in query_words for w in ['живучий', 'tank']): 
        score += row['hp'] * 0.4 + row['defense'] * 0.3
    if any(w in query_words for w in ['умный', 'smart']): 
        score += row['sp_attack'] * 0.6
        
    if score == 0: score = random.uniform(10, 30)
    return score

def process_command():
    query = entry.get().strip().lower()
    text_area.delete(1.0, tk.END)
    
    if not query:
        text_area.insert(tk.END, "Введите запрос!\n")
        return

    if query.startswith("имя "):
        name_search = query.replace("имя ", "")
        found = df[df['name'].str.lower().str.contains(name_search)]
        if not found.empty:
            text_area.insert(tk.END, f"Найдено по имени '{name_search}':\n")
            for _, row in found.iterrows():
                text_area.insert(tk.END, f"- {row['name']} (Тип: {row['type1']})\n")
        else:
            text_area.insert(tk.END, "Покемон не найден.\n")
        return

    if query.startswith("отзыв "):
        parts = query.replace("отзыв ", "").split(" ", 1)
        if len(parts) == 2:
            p_name, review_text = parts
            match = df[df['name'].str.lower() == p_name.lower()]
            if not match.empty:
                real_name = match.iloc[0]['name']
                if real_name not in reviews_db: reviews_db[real_name] = []
                reviews_db[real_name].append(review_text)
                text_area.insert(tk.END, f"Отзыв для {real_name} добавлен!\n")
            else:
                text_area.insert(tk.END, "Покемон не найден для отзыва.\n")
        else:
            text_area.insert(tk.END, "Формат: отзыв ИмяПокемона ТекстОтзыва\n")
        return

    if query == "статистика":
        text_area.insert(tk.END, "--- Статистика отзывов ---\n")
        if not reviews_db:
            text_area.insert(tk.END, "Отзывов нет.\n")
        else:
            for p, revs in reviews_db.items():
                text_area.insert(tk.END, f"{p}: {len(revs)} отзыв(ов)\n")
        return

    if query == "слабые":
        df['total'] = df['hp'] + df['attack'] + df['defense'] + df['sp_attack'] + df['sp_defense'] + df['speed']
        weak = df.nsmallest(5, 'total')
        text_area.insert(tk.END, "--- ТОП 5 СЛАБЫХ ---\n")
        for _, row in weak.iterrows():
            text_area.insert(tk.END, f"{row['name']} (Сумма статов: {row['total']})\n")
        return

    if ":" in query and "-" in query:
        try:
            stat, range_vals = query.split(":")
            min_v, max_v = map(float, range_vals.split("-"))
            if stat in df.columns:
                filtered = df[(df[stat] >= min_v) & (df[stat] <= max_v)]
                text_area.insert(tk.END, f"--- Диапазон {stat} ({min_v}-{max_v}) ---\n")
                if filtered.empty:
                    text_area.insert(tk.END, "Никого не найдено.\n")
                else:
                    for _, row in filtered.head(5).iterrows():
                        text_area.insert(tk.END, f"{row['name']} ({stat}: {row[stat]})\n")
            else:
                text_area.insert(tk.END, f"Колонка '{stat}' не найдена.\n")
        except:
            text_area.insert(tk.END, "Ошибка формата. Пример: hp:50-100\n")
        return

    words = query.split()
    scores = []
    for _, row in df.iterrows():
        s = calculate_score(row, words)
        scores.append({'row': row, 'score': s})
    
    scores.sort(key=lambda x: x['score'], reverse=True)
    
    text_area.insert(tk.END, f"--- РЕКОМЕНДАЦИЯ для '{query}' ---\n")
    for item in scores[:5]:
        row = item['row']
        percent = min(100, int((item['score'] / 150) * 100))
        text_area.insert(tk.END, f"{row['name']} | Тип: {row['type1']} | Совместимость: {percent}%\n")

root = tk.Tk()
root.title("Pokemon Recommender (Grade 4)")
root.geometry("500x400")

tk.Label(root, text="Команды: имя [покемон], отзыв [имя] [текст], статистика, слабые, hp:10-50", 
         fg="gray", font=("Arial", 8)).pack(pady=5)

frame = tk.Frame(root)
frame.pack(fill=tk.X, padx=10)

entry = tk.Entry(frame, width=40)
entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

tk.Button(frame, text="Найти", command=process_command).pack(side=tk.LEFT, padx=5)

text_area = tk.Text(root, height=20)
text_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

root.mainloop()