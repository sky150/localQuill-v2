# Override base run. Streaming no clue how.
from .base import Task

class AutocompleteTask(Task):
    name = "autocomplete"
    report_cutoff = False  # max_tokens=20 stops every reply at the cap on purpose
    
    # ToDo: Implement streaming for real-time autocomplete responses
