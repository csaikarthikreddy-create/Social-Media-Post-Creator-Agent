# Social Media Content Planning Agent

Automated content generation for Twitter threads and LinkedIn posts from blog articles using CrewAI and Google Gemini.

## Features

- 📝 Scrapes blog posts using Firecrawl
- 🐦 Generates Twitter threads with structured output
- 💼 Generates LinkedIn posts with professional formatting
- 🔄 Uses CrewAI Flow for orchestration
- 🔁 Retry logic with exponential backoff for API reliability
- ⚡ Lazy initialization for efficient resource usage

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Configuration

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_api_key_here
FIRECRAWL_API_KEY=your_firecrawl_api_key_here
```

**Getting API Keys:**
- **Google API Key**: Get from [Google AI Studio](https://aistudio.google.com/app/apikey)
- **Firecrawl API Key**: Get from [Firecrawl](https://firecrawl.dev)

### 3. Run the Script

```bash
python socialAgentGemini.py
```

## Configuration

### Script Configuration

Edit `socialAgentGemini.py` to customize:

```python
# Line 217-218: Change blog URL and post type
flow.state.blog_post_url = "https://your-blog-url.com/article"
flow.state.post_type = "linkedin"  # or "twitter"
```

### Agent Configuration

Edit `config/planner_agents.yaml` to customize agent behavior:
- `draft_analyzer` - Analyzes blog content
- `twitter_thread_planner` - Plans Twitter threads
- `linkedin_post_planner` - Plans LinkedIn posts

### Task Configuration

Edit `config/planner_tasks.yaml` to customize task descriptions and expected outputs.

### Style Templates

Edit example files to change output style:
- `assets/example_threads.txt` - Twitter thread style guide
- `assets/example_linkedin.txt` - LinkedIn post style guide

## Architecture

The script uses CrewAI's Flow pattern with the following stages:

1. **@start()** - `scrape_blog_post()`: Scrapes and saves blog content
2. **@router()** - `select_platform()`: Routes to appropriate platform handler
3. **@listen()** - `generate_twitter_thread()` or `generate_linkedin_post()`: Creates content
4. **@listen()** - `save_plan()`: Saves output as JSON

### Key Design Patterns

- **Lazy Initialization**: Agents and crews created only when needed
- **Retry with Backoff**: Handles API rate limits gracefully
- **Structured Output**: Uses Pydantic models for type-safe results
- **State Management**: Flow state carries data between stages

## Output

Generated content is saved to `output/` directory:

- `{blog_title}_twitter.json` - Twitter thread structure
- `{blog_title}_linkedin.json` - LinkedIn post structure

## Project Structure

```
crewAgents/
├── socialAgentGemini.py      # Main script
├── config/
│   ├── planner_agents.yaml   # Agent configurations
│   └── planner_tasks.yaml    # Task configurations
├── assets/
│   ├── example_threads.txt   # Twitter style template
│   └── example_linkedin.txt  # LinkedIn style template
├── output/                   # Generated content (gitignored)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Requirements

- Python 3.8+
- Google Gemini API key (free tier available)
- Firecrawl API key

## Usage Examples

### Generate LinkedIn Post

```python
# In socialAgentGemini.py
flow.state.post_type = "linkedin"
flow.kickoff()
```

### Generate Twitter Thread

```python
# In socialAgentGemini.py
flow.state.post_type = "twitter"
flow.kickoff()
```

## Troubleshooting

### Rate Limit Errors

If you encounter rate limit errors:
- The script includes retry logic with 2-second backoff
- Consider using `gemini-2.5-flash` (has free tier quota)
- Wait a few seconds and retry

### API Key Errors

- Ensure `.env` file exists and contains valid API keys
- Check that environment variables are loaded correctly
- Verify API keys have sufficient quota/credits

### Empty Output

- Check that the blog URL is accessible
- Verify Firecrawl API key is valid
- Ensure example template files exist in `assets/`

## License

See LICENSE file for details.

## Contributing

Feel free to open issues or submit pull requests for improvements!
