import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import joblib
import pandas as pd

model_name = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

scoring_model = joblib.load("best_model (1).joblib")

def score_client(
    person_income: float,
    loan_amnt: float,
    person_age: float = 30.0,
    person_gender: str = "male",
    person_education: str = "Bachelor",
    person_emp_exp: int = 3,
    person_home_ownership: str = "RENT",
    loan_intent: str = "PERSONAL",
    loan_int_rate: float = 11.5,
    cb_person_cred_hist_length: float = 4.0,
    credit_score: int = 650,
    previous_loan_defaults_on_file: str = "No"
) -> dict:
    """Assesses the probability of a client defaulting on a credit application using the trained ML model.

    Args:
        person_income: Annual or monthly income of the applicant.
        loan_amnt: Requested loan amount.
        person_age: Age of the applicant in years.
        person_gender: Gender ('male' or 'female').
        person_education: Education level ('High School', 'Associate', 'Bachelor', 'Master', 'Doctorate').
        person_emp_exp: Years of employment experience.
        person_home_ownership: Home ownership status ('RENT', 'OWN', 'MORTGAGE', 'OTHER').
        loan_intent: Purpose of the loan ('PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION').
        loan_int_rate: Interest rate of the loan in percent.
        cb_person_cred_hist_length: Length of credit history in years.
        credit_score: Credit score of the applicant (e.g. 500-850).
        previous_loan_defaults_on_file: Whether the applicant has previous defaults ('Yes' or 'No').
    """
    loan_percent_income = round(loan_amnt / max(person_income, 1.0), 4)

    input_df = pd.DataFrame(
        [
            {
                "person_age": float(person_age),
                "person_gender": person_gender,
                "person_education": person_education,
                "person_income": float(person_income),
                "person_emp_exp": int(person_emp_exp),
                "person_home_ownership": person_home_ownership,
                "loan_amnt": float(loan_amnt),
                "loan_intent": loan_intent,
                "loan_int_rate": float(loan_int_rate),
                "loan_percent_income": loan_percent_income,
                "cb_person_cred_hist_length": float(cb_person_cred_hist_length),
                "credit_score": int(credit_score),
                "previous_loan_defaults_on_file": previous_loan_defaults_on_file,
            }
        ]
    )


    default_prob = float(scoring_model.predict_proba(input_df)[0, 1])

    threshold = 0.35 
    approved = default_prob < threshold

    return {
        "approved": approved,
        "default_probability": round(default_prob, 4),
        "loan_percent_income": loan_percent_income,
        "threshold": threshold
    }


def get_tariffs(income: float, loan_amnt: float) -> dict:
    """Selects the exact matching bank credit plan based on client's income and requested loan amount.

    Args:
        income: Monthly income of the client in AMD.
        loan_amnt: Requested loan amount in AMD.
    """
    tariffs = [
        {
            "name": "Start",
            "max_amount": 1_500_000,
            "min_income": 200_000,
            "rate": 19.5,
            "term_months": 36,
        },
        {
            "name": "Online Smart",
            "max_amount": 5_000_000,
            "min_income": 350_000,
            "rate": 17.5,
            "term_months": 60,
        },
        {
            "name": "Profi / Premium",
            "max_amount": 15_000_000,
            "min_income": 700_000,
            "rate": 14.9,
            "term_months": 60,
        },
    ]

    eligible = [
        t for t in tariffs
        if income >= t["min_income"] and loan_amnt <= t["max_amount"]
    ]

    if not eligible:
        available_by_income = [t for t in tariffs if income >= t["min_income"]]
        max_possible = max((t["max_amount"] for t in available_by_income), default=0)
        return {
            "matched": False,
            "reason": f"Requested amount {loan_amnt} AMD exceeds limit for income {income} AMD.",
            "max_available_amount_by_tariff": max_possible,
        }

    best_plan = min(eligible, key=lambda x: x["rate"])
    return {
        "matched": True,
        "plan_name": best_plan["name"],
        "interest_rate": best_plan["rate"],
        "max_term_months": best_plan["term_months"],
    }



def simulate_what_if(
    person_income: float,
    requested_loan_amnt: float,
    person_age: float = 30.0,
    person_gender: str = "male",
    person_education: str = "Bachelor",
    person_emp_exp: int = 3,
    person_home_ownership: str = "RENT",
    loan_intent: str = "PERSONAL",
    loan_int_rate: float = 17.5,
    cb_person_cred_hist_length: float = 4.0,
    credit_score: int = 650,
    previous_loan_defaults_on_file: str = "No",
) -> dict:
    """Finds the maximum loan amount the ML model will approve if the initial request was rejected.

    Args:
        person_income: Monthly income of the applicant in AMD.
        requested_loan_amnt: Initially requested loan amount that was rejected.
        person_age: Age of the applicant in years.
        person_gender: Gender ('male' or 'female').
        person_education: Education level ('High School', 'Associate', 'Bachelor', 'Master', 'Doctorate').
        person_emp_exp: Years of employment experience.
        person_home_ownership: Home ownership status ('RENT', 'OWN', 'MORTGAGE', 'OTHER').
        loan_intent: Purpose of the loan ('PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION').
        loan_int_rate: Interest rate in percent.
        cb_person_cred_hist_length: Length of credit history in years.
        credit_score: Credit score of the applicant.
        previous_loan_defaults_on_file: Previous defaults ('Yes' or 'No').
    """
    for factor in [0.8, 0.65, 0.5, 0.35, 0.2]:
        candidate_amount = round(requested_loan_amnt * factor, -4)
        if candidate_amount < 100_000:
            break

        check = score_client(
            person_income=person_income,
            loan_amnt=candidate_amount,
            person_age=person_age,
            person_gender=person_gender,
            person_education=person_education,
            person_emp_exp=person_emp_exp,
            person_home_ownership=person_home_ownership,
            loan_intent=loan_intent,
            loan_int_rate=loan_int_rate,
            cb_person_cred_hist_length=cb_person_cred_hist_length,
            credit_score=credit_score,
            previous_loan_defaults_on_file=previous_loan_defaults_on_file,
        )
        if check["approved"]:
            return {
                "counter_offer_available": True,
                "recommended_loan_amnt": candidate_amount,
                "new_default_probability": check["default_probability"],
            }

    return {
        "counter_offer_available": False,
        "reason": "Even reduced loan amounts exceed acceptable default risk for this profile.",
    }


tools = [score_client, get_tariffs, simulate_what_if]
tools_map = {
    "score_client": score_client,
    "get_tariffs": get_tariffs,
    "simulate_what_if": simulate_what_if,
}


def ask_agent(question: str):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior bank credit underwriter. Follow these rules strictly:\n"
                "1. Always call score_client first.\n"
                "2. If score_client returns approved=False, you MUST call simulate_what_if to find a smaller approved amount.\n"
                "3. Call get_tariffs using the approved amount (either the original amount if approved, or recommended_loan_amnt from simulate_what_if).\n"
                "4. Once done, provide a clear final response in English with exact numbers."
            ),
        },
        {"role": "user", "content": question},
    ]

    called_tools = set()
    need_what_if = False

    for _ in range(6):
        required_count = 3 if need_what_if else 2
        current_tools = None if len(called_tools) >= required_count else tools

        text = tokenizer.apply_chat_template(
            messages, tools=current_tools, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.1)
        response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )


        if "<tool_call>" in response:
            raw_json = response.split("<tool_call>")[1].split("</tool_call>")[0].strip()
            call_data = json.loads(raw_json)
            func_name = call_data["name"]
            args = call_data["arguments"]

            print(f"The agent invokes a tool: {func_name}({args})")
            try:
                result = tools_map[func_name](**args)
                if func_name == "score_client" and not result.get("approved", True):
                    need_what_if = True
            except Exception as e:
                result = f"Error calling {func_name}: {str(e)}"

            called_tools.add(func_name)
            messages.append({
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": func_name, "arguments": args}}]
            })
            messages.append({"role": "tool", "name": func_name, "content": str(result)})
        else:
            return response

    return "Agent step limit exceeded."


if __name__ == '__main__':
    print(ask_agent("Client is 28 years old, with an income of 400,000 AMD, and is requesting a loan of 3,000,000 AMD. Should we approve it?"))
