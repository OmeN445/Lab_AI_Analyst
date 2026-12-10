import json
import os
import zipfile
from typing import Any, Dict, Optional
import pandas as pd


def load_and_merge_data(data_dir: str = "data") -> pd.DataFrame:
    """Завантажує CSV-таблиці (або дістає їх із .twbx) та формує вітрину користувачів."""
    files = ["registrations.csv", "payments.csv", "sessions.csv", "country_info_dict.csv"]
    loaded: Dict[str, pd.DataFrame] = {}

    if all(os.path.exists(os.path.join(data_dir, f)) for f in files):
        for f in files:
            loaded[f.replace(".csv", "")] = pd.read_csv(os.path.join(data_dir, f))
    else:
        twbx_files = [fn for fn in os.listdir(".") if fn.endswith(".twbx")]
        if not twbx_files:
            raise FileNotFoundError(
                "Не знайдено CSV-файлів у папці data/ або файлу .twbx у поточній директорії."
            )
        os.makedirs(data_dir, exist_ok=True)
        with zipfile.ZipFile(twbx_files[0], "r") as zf:
            for member in zf.namelist():
                if member.endswith(".csv"):
                    base = os.path.basename(member)
                    out_path = os.path.join(data_dir, base)
                    with zf.open(member) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    loaded[base.replace(".csv", "")] = pd.read_csv(out_path)

    reg = loaded["registrations"].copy()
    cnt = loaded["country_info_dict"].copy()
    pay = loaded["payments"].copy()
    ses = loaded["sessions"].copy()

    ses_agg = ses.groupby("user_id", as_index=False).agg(
        sessions_count=("session_number", "count"),
        total_duration_sec=("duration", "sum"),
    )
    pay_agg = pay.groupby("user_id", as_index=False).agg(
        payments_count=("amount_usd", "count"),
        total_revenue_usd=("amount_usd", "sum"),
    )

    df = (
        reg.merge(cnt, on="country_code", how="left")
        .merge(ses_agg, on="user_id", how="left")
        .merge(pay_agg, on="user_id", how="left")
    )
    df["sessions_count"] = df["sessions_count"].fillna(0).astype(int)
    df["total_duration_sec"] = df["total_duration_sec"].fillna(0).astype(float)
    df["payments_count"] = df["payments_count"].fillna(0).astype(int)
    df["total_revenue_usd"] = df["total_revenue_usd"].fillna(0.0).astype(float)
    df["country_name"] = df["country_name"].fillna("Unknown")
    df["app"] = df["app"].fillna("unknown")
    return df


def _ask_gemini_json(
    prompt: str,
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
) -> Dict[str, Any]:
    """Викликає Gemini API та повертає розпарсений JSON-словник."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Не задано GEMINI_API_KEY.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return json.loads((response.text or "").strip())


def auto_eda(df: pd.DataFrame, api_key: Optional[str] = None) -> Dict[str, Any]:
    """1. Автоматичний EDA: цифри рахує Pandas, текст і висновки генерує Gemini."""
    if df is None or df.empty:
        return {"status": "empty", "message": "Таблиця порожня — немає даних для аналізу."}

    summary_stats = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    prompt = (
        "Ти продуктовий аналітик. На основі точних цифр EDA, порахованих у Pandas, "
        "не вигадуй нових чисел і поверни JSON з ключами: "
        "'quality_overview' (рядок), 'data_issues' (список рядків), 'next_steps' (список рядків).\n\n"
        f"{json.dumps(summary_stats, ensure_ascii=False, indent=2)}"
    )
    return _ask_gemini_json(prompt, api_key=api_key)


def suggest_hypotheses(df: pd.DataFrame, api_key: Optional[str] = None) -> Dict[str, Any]:
    """2. Генерація гіпотез на основі реальних зрізів у Pandas."""
    if df is None or df.empty:
        return {"hypotheses": []}

    slices = {
        "total_users": int(len(df)),
        "paying_users": int((df["total_revenue_usd"] > 0).sum()),
        "total_revenue_usd": round(float(df["total_revenue_usd"].sum()), 2),
        "by_app": (
            df.groupby("app", as_index=False)
            .agg(
                users=("user_id", "count"),
                revenue_usd=("total_revenue_usd", "sum"),
                avg_sessions=("sessions_count", "mean"),
            )
            .sort_values("revenue_usd", ascending=False)
            .round(2)
            .to_dict(orient="records")
        ),
        "top_countries": (
            df.groupby("country_name", as_index=False)
            .agg(users=("user_id", "count"), revenue_usd=("total_revenue_usd", "sum"))
            .sort_values("revenue_usd", ascending=False)
            .head(5)
            .round(2)
            .to_dict(orient="records")
        ),
    }
    prompt = (
        "Ти senior product analyst. Сформулюй 6 конкретних бізнес-гіпотез на основі цих агрегацій "
        "з прив'язкою до реальних цифр. Поверни JSON з ключем 'hypotheses' — список об'єктів "
        "з полями: 'title', 'metric_evidence', 'check_action'.\n\n"
        f"{json.dumps(slices, ensure_ascii=False, indent=2)}"
    )
    return _ask_gemini_json(prompt, api_key=api_key)


def ask_data(df: pd.DataFrame, question: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """3. Natural Language to Pandas: генерує код Pandas, показує його та виконує."""
    if not question or not str(question).strip():
        return {"error": "Порожнє запитання."}
    if df is None or df.empty:
        return {"error": "Таблиця порожня."}

    schema = {
        "columns": list(df.columns),
        "sample": df.head(2).to_dict(orient="records"),
    }
    prompt = (
        "Напиши короткий безпечний код на Pandas для DataFrame `df` під запитання користувача. "
        "Використовуй лише `df` та `pd`, без імпортів і файлів. Поклади результат у змінну `result`. "
        "Якщо запит нелогічний або не стосується колонок `df`, зроби `pandas_code` порожнім рядком і "
        "поясни це в `explanation`. Поверни JSON: {'pandas_code': '...', 'explanation': '...'}.\n\n"
        f"Схема: {json.dumps(schema, ensure_ascii=False, default=str)}\n"
        f"Запитання: {question}"
    )
    spec = _ask_gemini_json(prompt, api_key=api_key)
    code_str = (spec.get("pandas_code") or "").strip()
    forbidden = ["import ", "open(", "exec(", "eval(", "os.", "sys.", "to_csv"]

    if not code_str or any(bad in code_str for bad in forbidden):
        return {
            "question": question,
            "pandas_code": code_str,
            "result": None,
            "explanation": spec.get("explanation", "Неможливо виконати запит для цих даних."),
        }

    env = {"df": df.copy(), "pd": pd}
    try:
        exec(code_str, {}, env)
        res = env.get("result")
        if isinstance(res, pd.DataFrame):
            res = res.head(10).to_dict(orient="records")
        elif isinstance(res, pd.Series):
            res = res.head(10).to_dict()
    except Exception as e:
        res = f"Помилка: {e}"

    return {
        "question": question,
        "pandas_code": code_str,
        "result": res,
        "explanation": spec.get("explanation", ""),
    }


def generate_executive_summary(metrics_dict: Dict[str, Any], api_key: Optional[str] = None) -> Dict[str, Any]:
    """4. Короткий бізнес-звіт для стейкхолдерів."""
    prompt = (
        "Сформуй стислий executive summary українською мовою на основі метрик (не вигадуй нових цифр). "
        "Поверни JSON з ключами: 'what_happened', 'why_it_matters', 'next_actions' (список з 3 пунктів).\n\n"
        f"{json.dumps(metrics_dict, ensure_ascii=False, indent=2)}"
    )
    return _ask_gemini_json(prompt, api_key=api_key)