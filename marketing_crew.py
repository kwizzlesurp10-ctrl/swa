import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool  # For web search; requires SERPER_API_KEY
# from langchain_google_genai import ChatGoogleGenerativeAI # Removed in favor of native LLM

# Load environment variables (create .env with GEMINI_CLI_API and SERPER_API_KEY)
load_dotenv()
os.environ['SERPER_API_KEY'] = os.getenv('SERPER_API_KEY')

# Initialize LLM (using Gemini 1.5 Flash for efficiency)
try:
    gemini_api_key = os.getenv('GEMINI_CLI_API')
    if not gemini_api_key:
        raise ValueError("GEMINI_CLI_API not found in environment variables.")
    
    llm = LLM(
        model="gemini/gemini-2.5-flash",
        api_key=gemini_api_key
    )
except Exception as e:
    print(f"Error initializing LLM: {e}")
    exit(1)

# Define Agents
search_agent = Agent(
    role='Market Researcher',
    goal='Conduct thorough research on the product, target audience, market trends, and competitors to provide data for marketing copy.',
    backstory='You are an expert market analyst with access to web search tools. Focus on reliable sources and summarize key insights.',
    tools=[SerperDevTool()],  # Web search tool
    llm=llm,
    verbose=True,
    allow_delegation=False
)

writer_agent = Agent(
    role='Marketing Copywriter',
    goal='Draft compelling marketing copy based on research, highlighting product benefits, unique selling points, and calls-to-action.',
    backstory='You are a creative copywriter specializing in persuasive advertising. Use engaging language to appeal to the target audience.',
    llm=llm,
    verbose=True,
    allow_delegation=False
)

editor_agent = Agent(
    role='Copy Editor',
    goal='Review and refine the draft copy for clarity, grammar, tone, SEO, and maximum persuasive impact. Suggest improvements.',
    backstory='You are a seasoned editor with a keen eye for detail. Ensure the copy is concise, error-free, and optimized for conversion.',
    llm=llm,
    verbose=True,
    allow_delegation=False
)

# Function to create tasks dynamically based on product input
def create_tasks(product_name, product_description):
    research_task = Task(
        description=f"""
        Research the product '{product_name}' described as '{product_description}'.
        Gather info on:
        - Target audience demographics and pain points
        - Market trends and competitor products
        - Key benefits and unique features
        Summarize findings in a structured report (bullet points).
        """,
        expected_output='A concise research report in markdown format with bullet points.',
        agent=search_agent
    )

    writing_task = Task(
        description=f"""
        Using the research report, draft a 200-300 word marketing copy for '{product_name}'.
        Include:
        - Attention-grabbing headline
        - Body highlighting benefits and features
        - Strong call-to-action
        Focus on persuasive, engaging tone.
        """,
        expected_output='Draft marketing copy in markdown format.',
        agent=writer_agent
    )

    editing_task = Task(
        description=f"""
        Review the draft copy. Edit for:
        - Clarity and conciseness
        - Grammar and style
        - SEO keywords (e.g., integrate relevant terms from research)
        - Enhanced persuasion and flow
        Provide the final polished version.
        """,
        expected_output='Final edited marketing copy in markdown format.',
        agent=editor_agent
    )

    return [research_task, writing_task, editing_task]

# Create Crew
def build_marketing_crew(product_name, product_description):
    tasks = create_tasks(product_name, product_description)
    return Crew(
        agents=[search_agent, writer_agent, editor_agent],
        tasks=tasks,
        process=Process.sequential,  # Sequential execution
        verbose=True,  # Detailed logging
        tracing=True  # Enable tracing
    )

# Example Usage
if __name__ == "__main__":
    product_name = "Eco-Friendly Water Bottle"
    product_description = "A reusable bottle made from recycled materials, keeps drinks cold for 24 hours, BPA-free."
    
    try:
        crew = build_marketing_crew(product_name, product_description)
        result = crew.kickoff()
        print("Final Marketing Copy:\n")
        print(result)
    except Exception as e:
        import google.api_core.exceptions
        if isinstance(e, google.api_core.exceptions.ResourceExhausted):
            print("\nCRITICAL ERROR: Google Gemini Quota Exceeded.")
            print("Please check your Google Cloud project quota.")
        elif isinstance(e, ValueError) and "GEMINI_CLI_API" in str(e):
            print("\nCRITICAL ERROR: Missing GEMINI_CLI_API.")
            print("Please add GEMINI_CLI_API to your .env file.")
        else:
            print(f"\nAn unexpected error occurred: {e}")

