from crewai import Agent, Task, Crew, LLM
from dotenv import load_dotenv

load_dotenv()


# Initialize the LLM
llm = LLM(
    model="gemini/gemini-2.0-flash",
    temperature=0.3
)


# Define the Patient Agent
patient_agent = Agent(
    role="Patient",
    goal="Describe symptoms and seek medical advice",
    backstory="A concerned individual experiencing discomfort and looking for clarity on their health.",
    llm=llm,
    verbose=True
)


# Define the Doctor Agent
doctor_agent = Agent(
    role="Doctor",
    goal="Provide a possible diagnosis and next steps based on symptoms",
    backstory="A highly experienced general physician known for accurate remote assessments and patient care.",
    llm=llm,
    verbose=True
)

# Patient query
patient_symptom_query = (
    "I've been having  fever, chills, headache, and muscle pain."
    "I'm also feeling  Severe cases can involve seizures, breathing problems and unconsciousness. Should I be worried?"
)

# Define the task for the Patient Agent
patient_task = Task(
    description=(
        f"You are experiencing the following symptoms:\n\n"
        f"{patient_symptom_query}\n\n"
        "Clearly explain these symptoms to the doctor and request a diagnosis and advice."
    ),
    expected_output="A structured summary of symptoms to present to the doctor.",
    agent=patient_agent
)

# Define the task for the Doctor Agent
doctor_task = Task(
    description=(
        "You received the patient's symptom description. Analyze the information and provide:\n"
        "- A likely diagnosis\n"
        "- Immediate next steps (e.g., rest, medication, tests)\n"
        "- Advice on whether to visit a clinic or hospital\n"
        "Make sure your advice is actionable and easy to understand."
    ),
    expected_output="A short and clear diagnosis with next steps and recommendations.",
    agent=doctor_agent
)


# Create and run the Crew
crew = Crew(
    agents=[patient_agent, doctor_agent],
    tasks=[patient_task, doctor_task],
    verbose=True
)


result = crew.kickoff()