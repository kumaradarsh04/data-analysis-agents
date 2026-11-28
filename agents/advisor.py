import os
from .roles import prompt

def advise(role, evidence):
    """Optional local LLM specialist commentary. No raw dataset or generated-code execution."""
    endpoint = os.getenv("ML_LLM_URL", "").strip()
    if not endpoint:
        return None
    try:
        import requests
        r = requests.post(endpoint.rstrip("/")+"/chat/completions", headers={
            "Authorization": "Bearer "+os.getenv("ML_LLM_KEY","local")},
            json={"model":os.getenv("ML_LLM_MODEL","qwen2.5:3b"),
                  "messages":[{"role":"system","content":prompt(role)},
                              {"role":"user","content":str(evidence)[:3000]}],
                  "temperature":0.1,"max_tokens":350},timeout=90)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        return "Advisor unavailable: "+type(exc).__name__
