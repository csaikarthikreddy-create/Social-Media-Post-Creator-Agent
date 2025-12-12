import os
import json
import uuid
import yaml
import time
from pathlib import Path
from typing import Optional, Type, Any
from dotenv import load_dotenv
from pydantic import BaseModel

# CrewAI & LangChain
from crewai import Agent, Task, Crew
from crewai.flow.flow import Flow, start, router, listen, or_
from crewai_tools import DirectoryReadTool, FileReadTool
from langchain_google_genai import ChatGoogleGenerativeAI

# Firecrawl
from firecrawl import Firecrawl

# --- CONFIGURATION & SETUP ---

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path, override=True)

# Define Base Paths
BASE_DIR = Path(__file__).parent
CONFIG_DIR = BASE_DIR / 'config'
ASSETS_DIR = BASE_DIR / 'assets'
OUTPUT_DIR = BASE_DIR / 'output'

# Ensure directories exist
for directory in [ASSETS_DIR, OUTPUT_DIR]:
    directory.mkdir(exist_ok=True)

# --- DATA MODELS ---

class Tweet(BaseModel):
    content: str
    is_hook: bool = False 
    media_urls: Optional[list[str]] = []

class Thread(BaseModel):
    topic: str 
    tweets: list[Tweet]

class LinkedInPost(BaseModel):
    content: str
    media_url: Optional[str] = None

class ContentPlanningState(BaseModel):
    """State for the content planning flow"""
    blog_post_url: str = "https://openai.com/index/introducing-gpt-5-2/"  # Default URL
    draft_path: str = ""
    post_type: str = "linkedin"  # Must match @listen("linkedin") or @listen("twitter")
    path_to_example_threads: str = str(ASSETS_DIR / "example_threads.txt")
    path_to_example_linkedin: str = str(ASSETS_DIR / "example_linkedin.txt")

# --- FLOW DEFINITION ---

class CreateContentPlanningFlow(Flow[ContentPlanningState]):
    
    def __init__(self):
        super().__init__()
        self._load_configs()
        self._init_llm()
        self._init_tools()

    def _load_configs(self):
        """Load YAML configurations once"""
        with open(CONFIG_DIR / 'planner_agents.yaml', 'r') as f:
            self.agents_config = yaml.safe_load(f)
        with open(CONFIG_DIR / 'planner_tasks.yaml', 'r') as f:
            self.tasks_config = yaml.safe_load(f)

    def _init_llm(self):
        """Initialize LLM only once"""
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", # Using 2.5-flash which has free tier quota
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.7
        )

    def _init_tools(self):
        self.common_tools = [DirectoryReadTool(), FileReadTool()]

    def _create_agent(self, config_key: str) -> Agent:
        """Helper to create an agent on demand"""
        return Agent(
            config=self.agents_config[config_key],
            tools=self.common_tools,
            llm=self.llm,
            verbose=True
        )

    def _execute_crew_with_retry(self, crew: Crew, inputs: dict, max_retries: int = 3) -> Any:
        """Reusable retry logic for any crew execution"""
        for attempt in range(max_retries):
            try:
                print(f"## Executing Crew (Attempt {attempt + 1}/{max_retries})")
                result = crew.kickoff(inputs=inputs)
                
                # Validation: Ensure result isn't empty
                if result and result.pydantic:
                    return result
                
                print(f"!! Attempt {attempt + 1} returned empty content. Retrying...")
            except Exception as e:
                print(f"!! Attempt {attempt + 1} failed: {e}")
                time.sleep(2) # Backoff slightly
        
        raise RuntimeError("Max retries exceeded for Crew execution")

    @start()
    def scrape_blog_post(self):
        print(f"# Fetching draft from: {self.state.blog_post_url}")
        
        # Initialize Firecrawl
        app = Firecrawl(api_key=os.getenv("FIRECRAWL_API_KEY"))
        scrape_result = app.scrape(self.state.blog_post_url, formats=['markdown'])
        
        # Robust Metadata Extraction
        # Handles object attributes or dictionary keys gracefully
        metadata = getattr(scrape_result, 'metadata', {})
        if isinstance(metadata, dict):
            title = metadata.get('title', str(uuid.uuid4()))
        else:
            title = getattr(metadata, 'title', str(uuid.uuid4()))
            
        # Clean title for filesystem
        safe_title = "".join([c for c in title if c.isalpha() or c.isdigit() or c==' ']).rstrip().replace(" ", "_")
        
        self.state.draft_path = str(ASSETS_DIR / f"{safe_title}.md")
        
        # Save content
        markdown_content = getattr(scrape_result, 'markdown', '')
        with open(self.state.draft_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
            
        print(f"# Saved draft to: {self.state.draft_path}")
        return self.state

    @router(scrape_blog_post)
    def select_platform(self):
        """Route based on state"""
        # Ensure lowercase for safety
        return self.state.post_type.lower()

    @listen("twitter")
    def generate_twitter_thread(self):
        print(f"# Generating Twitter Thread...")
        
        # Lazy Agent Creation
        analyzer = self._create_agent('draft_analyzer')
        planner = self._create_agent('twitter_thread_planner')
        
        # Create Tasks
        task_analyze = Task(config=self.tasks_config['analyze_draft'], agent=analyzer)
        task_plan = Task(
            config=self.tasks_config['create_twitter_thread_plan'], 
            agent=planner,
            output_pydantic=Thread
        )
        
        crew = Crew(agents=[analyzer, planner], tasks=[task_analyze, task_plan], verbose=False)
        
        # Run with unified retry logic
        result = self._execute_crew_with_retry(
            crew=crew,
            inputs={'draft_path': self.state.draft_path, 'path_to_example_threads': self.state.path_to_example_threads}
        )
        return result

    @listen("linkedin")
    def generate_linkedin_post(self):
        print(f"# Generating LinkedIn Post...")
        
        # Lazy Agent Creation
        analyzer = self._create_agent('draft_analyzer')
        planner = self._create_agent('linkedin_post_planner')
        
        # Create Tasks
        task_analyze = Task(config=self.tasks_config['analyze_draft'], agent=analyzer)
        task_plan = Task(
            config=self.tasks_config['create_linkedin_post_plan'], 
            agent=planner, 
            output_pydantic=LinkedInPost
        )
        
        crew = Crew(agents=[analyzer, planner], tasks=[task_analyze, task_plan], verbose=False)
        
        # Run with unified retry logic
        result = self._execute_crew_with_retry(
            crew=crew,
            inputs={'draft_path': self.state.draft_path, 'path_to_example_linkedin': self.state.path_to_example_linkedin}
        )
        return result

    @listen(or_(generate_twitter_thread, generate_linkedin_post))
    def save_plan(self, result):
        if not result or not result.pydantic:
            print("No valid result to save.")
            return

        filename = Path(self.state.draft_path).stem + f"_{self.state.post_type}.json"
        out_path = OUTPUT_DIR / filename
        
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result.pydantic.model_dump(), f, indent=2)
            
        print(f"# Plan saved successfully to: {out_path}")

# --- EXECUTION ---

if __name__ == "__main__":
    flow = CreateContentPlanningFlow()
    flow.state.blog_post_url = "https://openai.com/index/introducing-gpt-5-2/"
    flow.state.post_type = "linkedin" 
    
    print("=" * 50)
    print(f"STARTING FLOW: {flow.state.post_type.upper()}")
    print("=" * 50)
    
    flow.kickoff()