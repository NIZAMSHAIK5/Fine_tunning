import json
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "training_data.jsonl")  # make sure it's .json

with open(file_path, "r") as f:
    data = json.load(f)   # ✅ parse JSON into a dictionary
    
# Load your original JSON file
# with open("training_data.jsonl", "r") as f:
#     data = json.load(f)

jsonl_lines = []

# 1. Employees - generate all possible Q&A for employee fields
for emp in data["employees"]:
    fields = ["employee_name", "employee_id", "email", "gcp_completion_date", "presentation"]
    for field in fields:
        prompt = f"What is the {field.replace('_', ' ')} of {emp['employee_name']}?"
        completion = emp[field]
        jsonl_lines.append({"prompt": prompt, "completion": completion})

# 2. Trainers - generate all Q&A for trainer fields
for trainer in data["trainers"]:
    for field in ["name", "designation", "department"]:
        prompt = f"What is the {field} of the trainer {trainer['name']}?"
        completion = trainer[field]
        jsonl_lines.append({"prompt": prompt, "completion": completion})

# 3. Training schedule - generate Q&A for module, topic, subtopics, and dates
for module in data["training_schedule"]:
    if "topics" in module:
        for topic in module["topics"]:
            # Module and topic
            prompt = f"What are the sub-topics of '{topic['topic_name']}' in {module['module']}?"
            completion = ", ".join(topic.get("sub_topics", []))
            jsonl_lines.append({"prompt": prompt, "completion": completion})

            # Start and end dates
            prompt_dates = f"When does '{topic['topic_name']}' in {module['module']} start and end?"
            completion_dates = f"Start: {topic['start_date']}, End: {topic['end_date']}"
            jsonl_lines.append({"prompt": prompt_dates, "completion": completion_dates})

# Save to JSONL
output_file = os.path.join(script_dir, "training_data_full.jsonl")

# Write JSONL to that path
with open(output_file, "w") as f:
    for item in jsonl_lines:
        f.write(json.dumps(item) + "\n")

print(f"Converted {len(jsonl_lines)} entries to JSONL for fine-tuning at:\n{output_file}")
