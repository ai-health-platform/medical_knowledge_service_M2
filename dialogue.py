"""Dialogue de diagnostic avec l'API (serveur lancé sur le port 8002) : python dialogue.py"""
import json
import urllib.error
import urllib.request

URL = "http://localhost:8002/v1/diagnosis/steps"
TOKEN = "un-jeton-de-test"  # la valeur INTERNAL_TOKEN du .env


def call(body):
    request = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "X-Internal-Token": TOKEN})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["data"]


def main():
    body = {"request_id": "demo-1", "symptom": input("Décrivez vos symptômes : ")}
    step = 1
    while True:
        data = call(body)
        print("\nHypothèses :")
        for h in data.get("hypotheses", []):
            print("  %5.1f %%  %s" % (100 * h["probability"], h["disease"]))
        if data["state"] != "in_progress":
            print(data.get("emergency_message") or "\nFin : %s" % data.get("stop_reason"))
            print("Ceci n'est pas un diagnostic : consultez un médecin.")
            return
        question = data["next_question"]
        answer = ""
        while answer not in ("o", "n", "?"):
            answer = input("\n%s (o / n / ?) : " % question["text"]).strip().lower()
        step += 1
        body = {"request_id": "demo-%d" % step, "diagnosis_state": data["diagnosis_state"],
                "answer": {"question_id": question["question_id"],
                           "value": {"o": "oui", "n": "non", "?": "ne_sait_pas"}[answer]}}


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        print("Erreur", e.code, e.read().decode("utf-8", "replace"))
    except urllib.error.URLError:
        print("Serveur injoignable : lancez « python manage.py runserver 8002 »")
