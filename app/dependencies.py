
from app.pipeline.graph import state_graph

# Construct the graph once when the application starts.
workflow = None

def initialize_workflow():
    global workflow

    if workflow is None:
        workflow = state_graph()
    return workflow


def get_workflow():

    if workflow is None:
        raise RuntimeError("Translation workflow is not initialized")
    return workflow
