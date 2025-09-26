import asyncio
from browser_use import Agent, Browser, Tools
from browser_use.llm import ChatOpenAI

async def main():
    browser = Browser(
        headless=True,  # Run in headless mode to reduce overhead
        cdp_url="http://localhost:9222"
    )

    tools = Tools()

    # Use cheaper GPT-4 Mini model with optimized settings
    llm = ChatOpenAI(
        model="gpt-4o-mini",  # Much cheaper than gpt-4
        api_key="",  # Replace with your actual key
        temperature=0.1,  # Lower temperature for more deterministic responses   # Limit response length to reduce costs
    )

    # Batch URLs into smaller groups to reduce context size per run
    urls = [
        "https://www.instagram.com/adamfahmy24/",
        "https://www.instagram.com/diegofravila/",
        "https://www.instagram.com/yahya_amriii/",
        "https://www.instagram.com/grantjwilson/",
        "https://www.instagram.com/lepariskay/",
        # ... (include all your URLs here)
    ]
    
    # Process in batches of 10-15 URLs to minimize context size
    batch_size = 10
    total_tokens = 0
    
    for i in range(0, len(urls), batch_size):
        batch_urls = urls[i:i+batch_size]
        url_list = "\n".join(batch_urls)
        
        # More concise and specific task description
        task = f'''Process these Instagram profiles in order:
{url_list}

For each URL:
1. Navigate to profile
2. Check: human account, 3+ posts, public
3. If criteria met AND not already following: follow, like first post, comment briefly
4. Move to next URL

Be efficient - skip private/business accounts quickly.'''

        agent = Agent(
            task=task,
            llm=llm,
            browser=browser,
            tools=tools,
            max_actions_per_step=3,  # Limit actions to reduce token usage
        )

        try:
            history = await agent.run()
            total_tokens += history.usage.total_tokens
            print(f"Batch {i//batch_size + 1} completed. Tokens used: {history.usage.total_tokens}")
            
            # Optional: Add delay between batches to avoid rate limiting
            await asyncio.sleep(2)
            
        except Exception as e:
            print(f"Error processing batch {i//batch_size + 1}: {e}")
            continue

    print("Current URL:", await browser.get_current_page_url())
    print("Total tokens spent:", total_tokens)



if __name__ == "__main__":
    # Choose your approach:
    asyncio.run(main())  # Optimized GPT-4 Mini
    # asyncio.run(ultra_efficient_main())  # Ultra-cheap GPT-3.5