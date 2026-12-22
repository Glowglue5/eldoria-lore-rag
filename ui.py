import gradio as gr
from src.engine import LoreRAGEngine

engine = LoreRAGEngine()

PERSONAS = {
    "Eldoria Recordkeeper (Default)": (
        "a meticulous recordkeeper who speaks with scholarly precision and conciseness",
        "My ledgers and records contain no entry on that matter."
    ),
    "Grumpy Dwarven Blacksmith": (
        "a grumpy Mountain Dwarf master smith from Cinderpeak who speaks bluntly and briefly",
        "Bah! I forge Starlight Iron, I know nothing of such things."
    ),
    "Arcane Conclave Scholar": (
        "a High Elven scholar of the Arcane Conclave who speaks precisely and mysteries-mindedly",
        "The Conclave's archives hold no verified record of that subject."
    ),
}

def chat_fn(message: str, history: list, selected_persona: str) -> str:
    persona_desc, fallback_line = PERSONAS[selected_persona]
    res = engine.ask(question=message, persona=persona_desc, fallback_phrase=fallback_line)
    return res["answer"]

demo = gr.ChatInterface(
    fn=chat_fn,
    title="Eldoria Story & Lore Helper",
    additional_inputs=[
        gr.Dropdown(choices=list(PERSONAS.keys()), value="Eldoria Recordkeeper (Default)", label="Persona")
    ],
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
