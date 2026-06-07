"""
Main Entry Point - NLP-Enriched News Intelligence Platform

Run this file to execute the complete NLP pipeline:
1. Scrape news articles from web sources
2. Train topic classifier
3. Process all articles through NLP modules
4. Generate enriched output

Usage:
    python main.py              # Interactive menu
    python main.py all          # Run complete pipeline
    python main.py scrape       # Scrape articles only
    python main.py train        # Train classifier only
    python main.py process      # Process articles only
"""

import sys
from pathlib import Path
import subprocess
from datetime import datetime

# Add nlp_engine to path
sys.path.insert(0, str(Path(__file__).parent))


class NLPPipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self):
        self.project_dir = Path(__file__).parent
        self.data_dir = self.project_dir / "data"
        self.results_dir = self.project_dir / "results"
        
        # Use venv Python if available, otherwise fall back to sys.executable
        venv_python = self.project_dir / ".venv" / "bin" / "python"
        if venv_python.exists():
            self.python_exe = str(venv_python)
        else:
            self.python_exe = sys.executable
        
        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def print_header(self, title):
        """Print a formatted header."""
        print("\n" + "=" * 80)
        print(f"  {title}".center(80))
        print("=" * 80 + "\n")
    
    def print_step(self, step_num, title):
        """Print a step header."""
        print(f"\n{'─' * 80}")
        print(f"  Step {step_num}: {title}")
        print(f"{'─' * 80}\n")
    
    def run_command(self, script_path, step_name):
        """Run a Python script and handle errors."""
        try:
            print(f"Running {step_name}...\n")
            result = subprocess.run(
                [self.python_exe, str(script_path)],
                cwd=str(self.project_dir),
                capture_output=False
            )
            
            if result.returncode == 0:
                print(f"\n✅ {step_name} completed successfully!\n")
                return True
            else:
                print(f"\n❌ {step_name} failed with exit code {result.returncode}\n")
                return False
        except Exception as e:
            print(f"\n❌ Error running {step_name}: {str(e)}\n")
            return False
    
    def check_articles_exist(self):
        """Check if articles have been scraped."""
        articles_file = self.data_dir / "articles.json"
        return articles_file.exists()
    
    def check_model_exists(self):
        """Check if classifier model has been trained."""
        model_file = self.results_dir / "topic_classifier.pkl"
        return model_file.exists()
    
    def scrape_articles(self):
        """Step 1: Scrape news articles."""
        self.print_step(1, "NEWS SCRAPER - Fetch articles from web sources")
        
        script = self.project_dir / "scraper_news.py"
        return self.run_command(script, "News Scraper")

    def train_classifier(self):
        """Step 2: Train topic classifier."""
        self.print_step(2, "TOPIC CLASSIFIER - Train 5-category classifier")
        
        script = self.project_dir / "results" / "training_model.py"
        return self.run_command(script, "Topic Classifier")
    
    def process_articles(self):
        """Step 3: Process articles through NLP pipeline."""
        self.print_step(3, "NLP ENRICHMENT - Process all articles")
        
        if not self.check_articles_exist():
            print("❌ No articles found. Please run scraper first.\n")
            return False
        
        if not self.check_model_exists():
            print("⚠️  Classifier model not found. Training now...\n")
            if not self.train_classifier():
                return False
        
        script = self.project_dir / "nlp_enriched_news.py"
        return self.run_command(script, "NLP Enrichment")
    
    def run_complete_pipeline(self):
        """Run the complete pipeline."""
        self.print_header("NLP-Enriched News Intelligence Platform")
        print("Starting complete pipeline execution...\n")
        
        start_time = datetime.now()
        
        steps = [
            ("Scraping news articles", self.scrape_articles),
            ("Training classifier", self.train_classifier),
            ("Processing articles", self.process_articles)
        ]
        
        completed = 0
        for step_name, step_func in steps:
            if step_func():
                completed += 1
            else:
                print(f"⚠️  Pipeline halted at: {step_name}\n")
                break
        
        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()
        
        self.print_header("Pipeline Complete")
        print(f"✅ Completed {completed}/{len(steps)} steps")
        print(f"⏱️  Total time: {elapsed:.1f} seconds\n")
        
        if completed == len(steps):
            print("🎉 All steps completed successfully!")
            self.print_results()
            return True
        else:
            print("⚠️  Some steps were skipped or failed.")
            return False
    
    def run_scrape_only(self):
        """Run only the scraper."""
        self.print_header("News Scraper")
        return self.scrape_articles()
    
    def run_train_only(self):
        """Run only the classifier training."""
        self.print_header("Topic Classifier Training")
        return self.train_classifier()
    
    def run_process_only(self):
        """Run only the article processing."""
        self.print_header("NLP Article Processing")
        
        if not self.check_articles_exist():
            print("❌ No articles found. Run scraper first:\n")
            print("  python main.py scrape\n")
            return False
        
        return self.process_articles()
    
    def print_results(self):
        """Print results summary."""
        print("\n📊 OUTPUT FILES GENERATED:")
        print("─" * 80)
        
        output_files = [
            ("results/enhanced_news.csv", "Enriched articles (300 with NLP fields)"),
            ("results/topic_classifier.pkl", "Trained classifier model"),
            ("results/learning_curves.png", "Model performance visualization"),
            ("results/processing_summary.txt", "Statistics and summary"),
            ("data/articles.json", "Raw articles (JSON)"),
            ("data/articles.csv", "Raw articles (CSV)"),
            ("data/articles.db", "Raw articles (SQLite)"),
        ]
        
        for filename, description in output_files:
            filepath = self.project_dir / filename
            if filepath.exists():
                size = filepath.stat().st_size
                if size > 1024*1024:
                    size_str = f"{size/(1024*1024):.1f} MB"
                elif size > 1024:
                    size_str = f"{size/1024:.1f} KB"
                else:
                    size_str = f"{size} B"
                print(f"  ✅ {filename:<30} ({size_str:<10}) - {description}")
            else:
                print(f"  ⚠️  {filename:<30} (missing)")
        
        print("\n📈 KEY STATISTICS:")
        print("─" * 80)
        
        summary_file = self.results_dir / "processing_summary.txt"
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                lines = f.readlines()
                # Print summary content
                for line in lines:
                    if any(x in line for x in ['Total', 'Topic', 'Sentiment', 'Scandal', 'Average']):
                        print(f"  {line.strip()}")
        
        print("\n🚀 NEXT STEPS:")
        print("─" * 80)
        print("  1. View enriched articles:")
        print("     head -5 results/enhanced_news.csv\n")
        print("  2. Check statistics:")
        print("     cat results/processing_summary.txt\n")
        print("  3. Analyze with your tool of choice (Excel, Pandas, etc.)\n")
    
    def show_menu(self):
        """Show interactive menu."""
        self.print_header("NLP-Enriched News Intelligence Platform")
        print("Choose an option:\n")
        print("  1. Run complete pipeline (all steps)")
        print("  2. Scrape articles only")
        print("  3. Train classifier only")
        print("  4. Process articles only")
        print("  5. Exit\n")
        
        choice = input("Enter your choice (1-5): ").strip()
        return choice
    
    def run_interactive(self):
        """Run interactive mode."""
        try:
            while True:
                try:
                    choice = self.show_menu()
                    
                    if choice == "1":
                        self.run_complete_pipeline()
                    elif choice == "2":
                        self.run_scrape_only()
                    elif choice == "3":
                        self.run_train_only()
                    elif choice == "4":
                        self.run_process_only()
                    elif choice == "5":
                        print("\n👋 Goodbye!\n")
                        break
                    else:
                        print("\n❌ Invalid choice. Please try again.\n")
                        continue
                    
                    # After operation completes, ask if user wants to continue
                    if choice in ["1", "2", "3", "4"]:
                        cont = input("\n🔄 Run another operation? (y/n): ").strip().lower()
                        if cont != 'y':
                            print("\n✨ Thank you for using NLP-Enriched News Intelligence Platform!")
                            print("👋 Goodbye!\n")
                            break
                        print()
                except KeyboardInterrupt:
                    print("\n\n⚠️  Operation interrupted by user.")
                    cont = input("Continue? (y/n): ").strip().lower()
                    if cont != 'y':
                        print("\n👋 Goodbye!\n")
                        break
                    print()
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            sys.exit(0)


def print_usage():
    """Print usage information."""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           NLP-Enriched News Intelligence Platform - Main Entry Point        ║
╚══════════════════════════════════════════════════════════════════════════════╝

USAGE:
    python main.py [command]

COMMANDS:
    all         Run complete pipeline (default if no command given)
    scrape      Scrape articles from web sources only
    train       Train topic classifier only
    process     Process articles through NLP pipeline only
    menu        Show interactive menu (default)

EXAMPLES:
    python main.py              # Show interactive menu
    python main.py all          # Run everything in sequence
    python main.py scrape       # Scrape articles only
    python main.py train        # Train model only
    python main.py process      # Process articles only

OUTPUT:
    • results/enhanced_news.csv        - 350 enriched articles
    • results/topic_classifier.pkl     - Trained model
    • results/learning_curves.png      - Performance charts
    • results/processing_summary.txt   - Statistics
    • data/articles.json               - Raw data
    • data/articles.csv                - Raw data

Documentation:
    See QUICKSTART.md for detailed usage instructions.

""")


def main():
    """Main entry point."""
    
    try:
        # Check if command line argument provided
        if len(sys.argv) > 1:
            command = sys.argv[1].lower()
            
            pipeline = NLPPipeline()
            
            if command == "help" or command == "-h" or command == "--help":
                print_usage()
            elif command == "all":
                pipeline.run_complete_pipeline()
            elif command == "scrape":
                pipeline.run_scrape_only()
            elif command == "train":
                pipeline.run_train_only()
            elif command == "process":
                pipeline.run_process_only()
            elif command == "menu":
                pipeline.run_interactive()
            else:
                print(f"\n❌ Unknown command: {command}\n")
                print_usage()
                sys.exit(1)
        else:
            # No arguments - show interactive menu
            pipeline = NLPPipeline()
            pipeline.run_interactive()
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user (Ctrl+C)")
        print("👋 Exiting gracefully...\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
