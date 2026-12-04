from backend.app.services.gpt_service import interpret_pair

result = interpret_pair(
    "breast",
    "CD276",
    "EPCAM"
)

print("\n========== GPT INTERPRETATION ==========")

print("SUCCESS:", result["success"])
print("PAIR:", result["pair_id"])
print("MODEL:", result["model"])
print("EVIDENCE GROUPS:", result["evidence_groups_used"])

print("\nINTERPRETATION:\n")
print(result["interpretation"])