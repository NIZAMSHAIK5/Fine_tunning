import json
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "training_data.jsonl")  # ensure it's .json

# Load your original JSON data
with open(file_path, "r") as f:
    data = json.load(f)

jsonl_lines = []
system_message = {
    "role": "system",
    "content": "You are an intelligent assistant designed to answer questions about employees, trainers, and training schedules."
}

# 1. Employees - generate all possible Q&A for employee fields
for emp in data["employees"]:
    fields = ["employee_name", "employee_id", "email", "gcp_completion_date", "presentation"]
    for field in fields:
        user_prompt = f"What is the {field.replace('_', ' ')} of {emp['employee_name']}?"
        assistant_reply = emp[field]
        jsonl_lines.append({
            "messages": [
                system_message,
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply}
            ]
        })

# 2. Trainers - generate all Q&A for trainer fields
for trainer in data["trainers"]:
    for field in ["name", "designation", "department"]:
        user_prompt = f"What is the {field} of the trainer {trainer['name']}?"
        assistant_reply = trainer[field]
        jsonl_lines.append({
            "messages": [
                system_message,
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply}
            ]
        })

# 3. Training schedule - generate Q&A for module, topic, subtopics, and dates
for module in data["training_schedule"]:
    if "topics" in module:
        for topic in module["topics"]:
            # Module and topic
            user_prompt = f"What are the sub-topics of '{topic['topic_name']}' in {module['module']}?"
            assistant_reply = ", ".join(topic.get("sub_topics", []))
            jsonl_lines.append({
                "messages": [
                    system_message,
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_reply}
                ]
            })

            # Start and end dates
            user_prompt_dates = f"When does '{topic['topic_name']}' in {module['module']} start and end?"
            assistant_reply_dates = f"Start: {topic['start_date']}, End: {topic['end_date']}"
            jsonl_lines.append({
                "messages": [
                    system_message,
                    {"role": "user", "content": user_prompt_dates},
                    {"role": "assistant", "content": assistant_reply_dates}
                ]
            })

# Save to JSONL
output_file = os.path.join(script_dir, "training_data_full_chat.jsonl")
with open(output_file, "w") as f:
    for item in jsonl_lines:
        f.write(json.dumps(item) + "\n")

print(f"Converted {len(jsonl_lines)} entries to ChatML-style JSONL for fine-tuning at:\n{output_file}")
