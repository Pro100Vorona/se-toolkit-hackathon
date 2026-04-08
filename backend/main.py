from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
import os
import httpx
import json
import asyncpg
import random

app = FastAPI(title="Term Explainer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LLM_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LLM_API_URL = "https://openrouter.ai/api/v1/chat/completions"
LLM_MODEL = "openrouter/free"

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "term_explainer")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

DB_USE = os.getenv("DB_USE", "false").lower() == "true"
db_pool = None
use_db = False

async def get_db():
    global db_pool, use_db
    if not use_db:
        return None
    if db_pool is None:
        try:
            db_pool = await asyncpg.create_pool(
                host=DB_HOST, port=DB_PORT, database=DB_NAME,
                user=DB_USER, password=DB_PASSWORD,
            )
        except Exception as e:
            print(f"DB connection failed, using in-memory storage: {e}")
            use_db = False
            return None
    return db_pool


async def init_db():
    global use_db
    use_db = DB_USE
    if not use_db:
        print("DB_USE is not set or false — using in-memory storage")
        return
    try:
        pool = await get_db()
        if pool is None:
            use_db = False
            print("Could not connect to DB — using in-memory storage")
            return
        async with pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS terms (
                    id SERIAL PRIMARY KEY,
                    term TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'en',
                    level TEXT NOT NULL DEFAULT 'student',
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id SERIAL PRIMARY KEY,
                    quiz_id TEXT NOT NULL,
                    score INT NOT NULL,
                    total_questions INT NOT NULL,
                    correct_answers INT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS quiz_questions (
                    id SERIAL PRIMARY KEY,
                    quiz_attempt_id INT REFERENCES quiz_attempts(id),
                    question_text TEXT NOT NULL,
                    question_type TEXT NOT NULL,
                    term TEXT,
                    is_correct BOOLEAN
                );
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS related_terms_map (
                    id SERIAL PRIMARY KEY,
                    term_id INT REFERENCES terms(id),
                    related_term TEXT NOT NULL
                );
            """)
        use_db = True
        print("PostgreSQL initialized successfully")
    except Exception as e:
        use_db = False
        print(f"DB init failed, using in-memory storage: {e}")


class TermRequest(BaseModel):
    term: str
    level: str = "student"

class QuizRequest(BaseModel):
    num_questions: int = 5
    question_types: list[str] = ["multiple_choice", "true_false", "matching"]

class QuizAnswer(BaseModel):
    question_id: int
    answer: str | int | bool | list[str] | dict | None = None

class ExplainResponse(BaseModel):
    term: str
    explanation: str
    language: str
    timestamp: str
    related_terms: list[str] = []
    further_study: list[str] = []


history: list[dict] = []
active_quizzes: dict[str, dict] = {}
quiz_attempts: list[dict] = []


def detect_language(text: str) -> str:
    cyrillic = sum(1 for c in text if '\u0400' <= c <= '\u04FF')
    total = len(text.strip())
    if total == 0:
        return "en"
    return "ru" if cyrillic / total > 0.3 else "en"


def build_explain_prompt(term: str, language: str, level: str) -> str:
    if language == "ru":
        level_prompts = {
            "child": "как будто объясняешь ребёнку 5 лет. Используй очень простые слова, аналогии из повседневной жизни. Без сложных терминов.",
            "student": "как будто объясняешь студенту. Простыми словами, с понятным примером из жизни.",
            "expert": "как будто объясняешь коллеге-эксперту. Используй профессиональную терминологию, опиши технические детали и нюансы.",
        }
        level_desc = level_prompts.get(level, level_prompts["student"])
        return (
            f"Объясни термин '{term}' {level_desc} "
            f"Ответ должен быть на русском языке. Формат:\n\n"
            f"**Определение:** ...\n\n"
            f"**Пример:** ..."
        )
    else:
        level_prompts = {
            "child": "as if explaining to a 5-year-old. Use very simple words, analogies from everyday life. No complex jargon.",
            "student": "as if explaining to a student. In simple words, with a clear real-life example.",
            "expert": "as if explaining to a fellow expert. Use professional terminology, describe technical details and nuances.",
        }
        level_desc = level_prompts.get(level, level_prompts["student"])
        return (
            f"Explain the term '{term}' {level_desc} "
            f"Respond in English. Format:\n\n"
            f"**Definition:** ...\n\n"
            f"**Example:** ..."
        )


def build_related_terms_prompt(term: str, explanation: str, language: str) -> str:
    lang = "на русском" if language == "ru" else "in English"
    return (
        f"Для термина '{term}' предложи:\n"
        f"1. 3-5 связанных терминов, которые полезно знать вместе с этим термином.\n"
        f"2. 2-3 термина для углублённого изучения, чтобы понять тему глубже.\n\n"
        f"Ответь строго в формате JSON {lang}:\n"
        f'{{"related": ["термин1", "термин2"], "further_study": ["термин3", "термин4"]}}\n'
        f"Только JSON, без лишних слов."
    )


def build_quiz_prompt(terms: list[dict], num_questions: int, question_types: list[str]) -> str:
    terms_text = "\n".join([f"- {t['term']}: {t['explanation']}" for t in terms])
    types_str = ", ".join(question_types)
    return (
        f"Generate a quiz with EXACTLY {num_questions} questions based on these terms:\n{terms_text}\n\n"
        f"Question types allowed: {types_str}\n\n"
        f"⚠️ IMPORTANT: You MUST return EXACTLY {num_questions} questions in the JSON array. Not more, not less.\n\n"
        f"Return ONLY valid JSON array with this exact structure:\n"
        f"[\n"
        f'  {{"id": 1, "type": "multiple_choice", "question": "...", "term": "...", "options": ["A", "B", "C", "D"], "correct_index": 0}},\n'
        f'  {{"id": 2, "type": "true_false", "question": "...", "term": "...", "statement": "...", "correct": true}},\n'
        f'  {{"id": 3, "type": "matching", "question": "Match terms with definitions", "pairs": {{"term1": "def1", "term2": "def2"}}}}\n'
        f"]\n\n"
        f"Use ONLY the language of the terms provided. No extra text, just JSON."
    )


async def call_llm(prompt: str) -> str:
    if not LLM_API_KEY:
        return "[DEMO] LLM API key не настроен. Объяснение будет заглушкой."

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            LLM_API_URL,
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/term-explainer",
                "X-Title": "Term Explainer",
            },
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        if response.status_code != 200:
            raise HTTPException(
                status_code=502, detail=f"LLM API error: {response.text}"
            )
        data = response.json()
        return data["choices"][0]["message"]["content"]


@app.on_event("startup")
async def startup():
    await init_db()


@app.post("/explain", response_model=ExplainResponse)
async def explain_term(request: TermRequest):
    if not request.term.strip():
        raise HTTPException(status_code=400, detail="Термин не может быть пустым")

    term = request.term.strip()
    level = request.level if request.level in ("child", "student", "expert") else "student"
    language = detect_language(term)

    prompt = build_explain_prompt(term, language, level)
    explanation = await call_llm(prompt)

    # Save to DB or in-memory
    term_id = None
    created_at = datetime.now()
    pool = await get_db()

    if pool and use_db:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "INSERT INTO terms (term, explanation, language, level) VALUES ($1, $2, $3, $4) RETURNING id, created_at",
                term, explanation, language, level,
            )
            term_id = row["id"]
            created_at = row["created_at"]

    # Always save to in-memory history (for quiz)
    history.append({
        "term": term,
        "explanation": explanation,
        "language": language,
        "level": level,
        "timestamp": created_at.isoformat(),
    })

    # Get related terms from AI
    related_terms = []
    further_study = []
    try:
        related_prompt = build_related_terms_prompt(term, explanation, language)
        related_resp = await call_llm(related_prompt)
        cleaned = related_resp.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("\n", 1)[0]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        related_data = json.loads(cleaned)
        related_terms = related_data.get("related", [])
        further_study = related_data.get("further_study", [])

        # Save related terms to DB
        if pool and use_db and term_id:
            async with pool.acquire() as conn:
                for rt in related_terms + further_study:
                    await conn.execute(
                        "INSERT INTO related_terms_map (term_id, related_term) VALUES ($1, $2)",
                        term_id, rt,
                    )
    except Exception as e:
        print(f"Related terms generation failed: {e}")
        related_terms = []
        further_study = []

    return ExplainResponse(
        term=term,
        explanation=explanation,
        language=language,
        timestamp=created_at.isoformat(),
        related_terms=related_terms,
        further_study=further_study,
    )


@app.post("/quiz/generate")
async def generate_quiz(request: QuizRequest):
    pool = await get_db()
    if pool and use_db:
        async with pool.acquire() as conn:
            rows = await conn.fetch("SELECT term, explanation, language FROM terms ORDER BY created_at DESC LIMIT 50")
            terms = [dict(r) for r in rows]
    else:
        terms = history

    if len(terms) < 2:
        raise HTTPException(
            status_code=400,
            detail="Нужно минимум 2 объяснённых термина для генерации теста. Объясните ещё термины!"
        )

    try:
        prompt = build_quiz_prompt(terms, request.num_questions, request.question_types)
        print(f"Generating quiz for {len(terms)} terms, {request.num_questions} questions")
        response_text = await call_llm(prompt)
        print(f"LLM response length: {len(response_text)}")

        # Парсим JSON из ответа — robust parsing
        cleaned = response_text.strip()
        if "```" in cleaned:
            start = cleaned.find("```")
            end_marker = cleaned.find("```", start + 3)
            if end_marker > start:
                inner = cleaned[start+3:end_marker]
                if inner.startswith("json"):
                    inner = inner[4:]
                cleaned = inner.strip()
        
        bracket_start = cleaned.find('[')
        bracket_end = cleaned.rfind(']')
        if bracket_start >= 0 and bracket_end > bracket_start:
            cleaned = cleaned[bracket_start:bracket_end+1]
        
        questions = json.loads(cleaned)
        if not isinstance(questions, list):
            raise ValueError("Expected JSON array")
        
        print(f"Successfully parsed {len(questions)} questions")
    except Exception as e:
        print(f"Quiz generation failed: {e}")
        raise HTTPException(status_code=502, detail=f"Ошибка генерации квиза: {str(e)}")

    quiz_id = f"quiz_{datetime.now().timestamp()}"
    active_quizzes[quiz_id] = {
        "questions": questions,
        "created_at": datetime.now().isoformat(),
    }

    return {
        "quiz_id": quiz_id,
        "questions": questions,
        "total": len(questions),
    }


@app.post("/quiz/{quiz_id}/submit")
async def submit_quiz(quiz_id: str, answers: list[QuizAnswer] = Body(...)):
    if quiz_id not in active_quizzes:
        raise HTTPException(status_code=404, detail="Квиз не найден")

    quiz = active_quizzes[quiz_id]
    questions = quiz["questions"]
    results = []
    correct_count = 0

    for ans in answers:
        question = next((q for q in questions if q["id"] == ans.question_id), None)
        if not question:
            continue

        is_correct = False
        user_answer = ans.answer

        try:
            if question["type"] == "multiple_choice":
                is_correct = user_answer == question["correct_index"]
            elif question["type"] == "true_false":
                if isinstance(user_answer, str):
                    is_correct = user_answer.lower() == str(question["correct"]).lower()
                else:
                    is_correct = user_answer == question["correct"]
            elif question["type"] == "matching":
                if isinstance(user_answer, dict):
                    correct_pairs = question.get("pairs", {})
                    is_correct = all(
                        user_answer.get(k, "").lower() == v.lower()
                        for k, v in correct_pairs.items()
                    )
        except Exception:
            is_correct = False

        if is_correct:
            correct_count += 1

        results.append({
            "question_id": ans.question_id,
            "correct": is_correct,
            "term": question.get("term", ""),
        })

    total = len(questions)
    score = round(correct_count / total * 100) if total > 0 else 0

    # Save to DB if available
    pool = await get_db()
    if pool and use_db:
        async with pool.acquire() as conn:
            attempt = await conn.fetchrow(
                "INSERT INTO quiz_attempts (quiz_id, score, total_questions, correct_answers) VALUES ($1, $2, $3, $4) RETURNING id",
                quiz_id, score, total, correct_count,
            )
            attempt_id = attempt["id"]

            for ans in answers:
                question = next((q for q in questions if q["id"] == ans.question_id), None)
                if question:
                    is_correct = any(r["correct"] for r in results if r["question_id"] == ans.question_id)
                    await conn.execute(
                        "INSERT INTO quiz_questions (quiz_attempt_id, question_text, question_type, term, is_correct) VALUES ($1, $2, $3, $4, $5)",
                        attempt_id,
                        question.get("question", ""),
                        question.get("type", ""),
                        question.get("term", ""),
                        is_correct,
                    )

    # Always save to in-memory for stats
    quiz_attempts.append({
        "quiz_id": quiz_id,
        "score": score,
        "total_questions": total,
        "correct_answers": correct_count,
        "created_at": datetime.now().isoformat(),
    })

    return {
        "score": score,
        "correct": correct_count,
        "total": total,
        "results": results,
    }


@app.get("/stats")
async def get_stats():
    pool = await get_db()
    if pool and use_db:
        async with pool.acquire() as conn:
            terms_count = await conn.fetchval("SELECT COUNT(*) FROM terms")
            quizzes_count = await conn.fetchval("SELECT COUNT(*) FROM quiz_attempts")
            avg_score = await conn.fetchval("SELECT COALESCE(AVG(score), 0)::int FROM quiz_attempts")
            recent = await conn.fetch("SELECT term, language, level, created_at FROM terms ORDER BY created_at DESC LIMIT 10")
            quiz_history = await conn.fetch("SELECT quiz_id, score, total_questions, correct_answers, created_at FROM quiz_attempts ORDER BY created_at DESC LIMIT 10")

        return {
            "terms_count": terms_count,
            "quizzes_count": quizzes_count,
            "avg_score": avg_score,
            "recent_terms": [dict(r) for r in recent],
            "quiz_history": [dict(r) for r in quiz_history],
        }
    else:
        # Fallback to in-memory
        avg = 0
        if quiz_attempts:
            avg = round(sum(q["score"] for q in quiz_attempts) / len(quiz_attempts))

        return {
            "terms_count": len(history),
            "quizzes_count": len(quiz_attempts),
            "avg_score": avg,
            "recent_terms": [{"term": h["term"], "language": h["language"], "level": h.get("level", "student"), "created_at": h["timestamp"]} for h in history[-10:]],
            "quiz_history": quiz_attempts[-10:],
        }


@app.get("/history")
async def get_history():
    pool = await get_db()
    if pool and use_db:
        async with pool.acquire() as conn:
            rows = await conn.fetch("SELECT term, explanation, language, level, created_at AS timestamp FROM terms ORDER BY created_at DESC LIMIT 50")
            return [dict(r) for r in rows]
    return history


@app.get("/health")
async def health():
    return {"status": "ok"}
