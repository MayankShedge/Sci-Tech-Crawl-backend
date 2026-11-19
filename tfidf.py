# Import the main processing function from our new pipeline
from processing_pipeline import process_and_store_url

# Define the list of seed URLs you want to add to the database
urls_to_process = [
    "https://www.geeksforgeeks.org/what-is-ai/",
    "https://azure.microsoft.com/en-us/overview/what-is-cloud-computing/",
    "https://www.ibm.com/think/topics/quantum-computing",
    "https://www.techtarget.com/whatis/definition/robotics",
    "https://aws.amazon.com/what-is/quantum-computing/",
    "https://builtin.com/robotics"
]

def main():
    """
    Processes a predefined list of URLs and stores their data in the database.
    """
    print("--- Starting Batch URL Processing ---")
    for url in urls_to_process:
        process_and_store_url(url)
    print("--- Batch Processing Complete ---")

# This ensures the script runs only when executed directly
if __name__ == "__main__":
    main()