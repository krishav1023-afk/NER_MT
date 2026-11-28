from ollama import chat

# Test 1: Ordinary text generation
print("\nTEST 1: Normal generation")

try:
    response = chat(
        model="gemma4",
        messages=[
            {"role": "user", "content": "Say hello in Spanish."}
        ]
    )
    print(response.message.content)
except Exception as e:
    print("FAILED:", repr(e))


# Test 2: JSON mode
print("\nTEST 2: JSON mode")

try:
    response = chat(
        model="gemma4",
        messages=[
            {
                "role": "user",
                "content": 'Return ONLY JSON: {"is_correct": true, "score": 0.95}'
            }
        ],
        format="json"
    )
    print(response.message.content)
except Exception as e:
    print("FAILED:", repr(e))


# Test 3: JSON Schema
print("\nTEST 3: JSON Schema")

schema = {
    "type": "object",
    "properties": {
        "is_correct": {"type": "boolean"},
        "score": {"type": "number"}
    },
    "required": ["is_correct", "score"]
}

try:
    response = chat(
        model="gemma4",
        messages=[
            {"role": "user", "content": "Return is_correct=true and score=0.95"}
        ],
        format=schema
    )
    print(response.message.content)
except Exception as e:
    print("FAILED:", repr(e))