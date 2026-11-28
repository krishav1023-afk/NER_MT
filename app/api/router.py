from app.config.config import get_settings 
import sqlite3 as sql
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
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
settings = get_settings()

@asynccontextmanager
async def life_span(app: FastAPI):

    checkpoint_conn = sql.connect(CHECKPOINT_DB, check_same_thread=False, timeout=30)
    checkpoint_conn.execute("PRAGMA journal_mode=DELETE") #rollback journal to manage transactions
    checkpoint_conn.execute("PRAGMA synchronous=FULL") #performs stronger synchronization to improve durability when committing transactions
    checkpoint_conn.execute("PRAGMA busy_timeout=30000") #If another transaction locks the database, SQLite waits up to 30,000 milliseconds (30 seconds) before returning a locking error
    checkpointer = SqliteSaver(checkpoint_conn) #SQLite becomes connected to LangGraph's persistence mechanism
    workflow = state_graph(checkpointer = checkpointer)

    app.state.checkpoint_conn = checkpoint_conn
    app.state.workflow = workflow
    app.state.workflow_lock = threading.Lock()
    print("FastAPI application initialized successfully.")
    yield

     # Cleanup when server shuts down
    checkpoint_conn.close()
    print("FastAPI application closed.")




app = FastAPI(title="Entity Machine Translation API", 
              description="API for entity retrieval, recovery and translation using LangGraph.",
              version="1.0.0",
              lifespan=life_span)

class QuestionRequest(BaseModel):

    text: str = Field(...,min_length=1, max_length=3000, description="User input")
    max_iterations: int = Field(default=2, ge=1, le=10)

def execute_question(question: QuestionRequest):

    question_text = question.text.strip()

    if not question_text: raise ValueError("Please Enter the Input.")

    #Generates question id
    ques_id = _question_id(question_text)

    #LangGraph thread configuration
    config = {"configurable": {"thread_id": f"semeval25-ner-t2-{ques_id}"}}
    
    #Load previously completed results
    completed_results = _load_completed_res(RESULTS_FILE)

    if ques_id in completed_results:

        saved_result = completed_results[ques_id].get("result", {})

        return {
            "question_id": ques_id,
            "question": question_text,
            "status": "already_completed",
            "translation": saved_result.get("translation", "No translation generated"),
            "result": saved_result
        }

    initial_state = {
                        "question": question_text,
                        "candidates": [],
                        "selected_entities": [],
                        "translation": "",
                        "is_correct": False,
                        "feedback": "",
                        "error_type": "unknown",
                        "iteration": 0,
                        "max_iterations": question.max_iterations,
                        "history": [],
                        "retrieval_hints": {},
                        "selection_feedback": {}
                    }

    workflow = app.state.workflow

    snapshot = workflow.get_state(config)

    if snapshot is not None and snapshot.values:

        if snapshot.next:
            print(f"Resuming workflow for question: {question_text}")

            result = workflow.invoke(None, config=config)

        else:

            print(f"Recovering completed checkpoint: {question_text}")

            result = dict(snapshot.values)

    else:

         print(f"Starting new workflow: {question_text}")

         result = workflow.invoke(initial_state,config=config)

    completed_results[ques_id] = {"question": question_text, "result": result}

    _save_json_atomically(RESULTS_FILE, completed_results)

    print(f"Saved result for question ID: {ques_id}")

    return {

        "question_id": ques_id,

        "question": question_text,

        "status": "completed",

        "translation": result.get("translation","No translation generated"),

        "result": result
    }

@app.get("/health")
def health_check():

    return {"status": "healthy", "message": "Machine Translation API is running."}

@app.post("/run")
def run_question(request: QuestionRequest):

    try:

        # Serialize access to shared workflow resources
        with app.state.workflow_lock:

            response = execute_question(request)

        return response

    except Exception as e:

        print(f"Workflow execution failed: {e}")

        raise HTTPException(status_code=500, detail="Workflow execution failed.")