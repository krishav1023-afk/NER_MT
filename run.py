from app.config.config import get_settings 
settings = get_settings()
# from app.entity_memory import WikidataClient
# from app.entity_memory import ClaimExtractor
# from app.entity_memory import RecoveryEngine
import sqlite3 as sql
from langgraph.checkpoint.sqlite import SqliteSaver
from app.pipeline import state_graph, _load_completed_res, _question_id, _save_json_atomically
from user_base import CHECKPOINT_DB, RESULTS_FILE

# print(f"App name: {settings.BATCH_SIZE}")

# labels = ["U.S."]
# client = WikidataClient(50,30,5)
# ff = client.search_by_labels(labels)
# claim = ClaimExtractor(client)
# Res = RecoveryEngine(client,claim)
# EM = Res.build(ff,False)
# h.chunk()

if __name__ == '__main__':


    completed_results = _load_completed_res(RESULTS_FILE)

    checkpoint_conn = sql.connect(CHECKPOINT_DB, check_same_thread=False, timeout=30)

    checkpoint_conn.execute("PRAGMA journal_mode=DELETE")
    checkpoint_conn.execute("PRAGMA synchronous=FULL")
    checkpoint_conn.execute("PRAGMA busy_timeout=30000")

    checkpointer = SqliteSaver(checkpoint_conn)

    workflow = state_graph(checkpointer = checkpointer)

    import json

    # input_file = "es_ES.jsonl"
    # output_file = "es_gpt_.json"

    data = []

    # with open(input_file, "r", encoding="utf-8") as f:
    #     for line in f:
    #         line = line.strip()

    #         if line:  # Skip empty lines
    #             data.append(json.loads(line))

    #     with open(output_file, "w", encoding="utf-8") as f:
    #         json.dump(data, f, ensure_ascii=False, indent=4)

    # print(f"Converted {input_file} to {output_file}")

    # @title
    # with open('/content/es_gpt_.json','r',encoding='utf-8') as f:
    #     questions = json.load(f)
    questions = [{'text':"Apple was founded by Steve Jobs in Cupertino on April 1, 1976"},
                 {'text':"My iPhone 18 overheats"}]

    try:

        for question in questions:

            ques_id = _question_id(question['text'])

            config = {"configurable": {"thread_id": f"semeval25-ner-t2-{ques_id}"}}

            if ques_id in completed_results:

                saved_results = completed_results[ques_id].get("result",{})
                print(f"\n Skipping already completed Question: {question['text']}\n")
                continue

            initial_state = {
                    "question": question['text'],
                    "candidates": [],
                    "selected_entities": [],
                    "translation": "",
                    "is_correct": False,
                    "feedback": "",
                    "error_type": "unknown",
                    "iteration": 0,
                    "max_iterations": 2,
                    "history": [],
                    "retrieval_hints": {},
                    "selection_feedback": {}
                }

            print(f"\n******* RUNNING WORKFLOW: {question['text']} *******")

            snapshot = workflow.get_state(config)

            if snapshot is not None and snapshot.values:

                if snapshot.next:
                    print(f"Continuing from saved graph checkpoint; next nodes: {snapshot.next}")

                    result = workflow.invoke(None, config=config)

                else:
                    print(f"Graph state is already complete; recovering saved state.")

                    result = dict(snapshot.values)

            else:
                result = workflow.invoke(initial_state, config=config)

            print("\n******* RESULT *******")
            print(result)
            print("\n===== TRANSLATION =====")
            print(result.get("translation", "No translation generated"))

            completed_results[ques_id] = {"question": question['text'], "result": result}

            _save_json_atomically(RESULTS_FILE, completed_results)

            print(f"[CHECKPOINT] Saved completed result to {RESULTS_FILE}")

    finally:
        checkpoint_conn.close()
