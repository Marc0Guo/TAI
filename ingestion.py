"""
Ingestion Pipeline for Info201 Book
Crawls Info201 chapters, extracts content, and stores in structured format.
"""

import requests
from bs4 import BeautifulSoup
import json
import re
from typing import List, Dict, Optional
from urllib.parse import urljoin, urlparse
import time


class Info201Ingestion:
    """Handles ingestion of Info201 book content."""

    BASE_URL = "https://faculty.washington.edu/otoomet/info201-book/"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.extracted_data = []

    def fetch_page(self, url: str) -> Optional[BeautifulSoup]:
        """Fetch and parse an HTML page."""
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            return BeautifulSoup(response.content, 'html.parser')
        except Exception as e:
            print(f"Error fetching {url}: {e}")
            return None

    def extract_chapter_title(self, soup: BeautifulSoup) -> str:
        """Extract chapter title from the page."""
        # Try different common patterns for chapter titles
        # Often in h1 or title tag
        title = soup.find('h1')
        if title:
            return title.get_text(strip=True)

        # Fallback to page title
        title_tag = soup.find('title')
        if title_tag:
            return title_tag.get_text(strip=True)

        return "Unknown Chapter"

    def extract_sections(self, soup: BeautifulSoup) -> List[Dict]:
        """Extract sections with their headings and content."""
        sections = []
        current_section = None

        # Find all heading elements (h1, h2, h3, h4, h5, h6)
        # and content between them
        elements = soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'code'])

        for element in elements:
            if element.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                # Save previous section if exists
                if current_section and (current_section['text_chunk'].strip() or current_section['code_block']):
                    sections.append(current_section)

                # Start new section
                section_title = element.get_text(strip=True)
                current_section = {
                    'section_title': section_title,
                    'text_chunk': '',
                    'code_block': None
                }

            elif element.name == 'pre' or (element.name == 'code' and element.find_parent('pre')):
                # Code block
                code_text = element.get_text()
                if code_text.strip():
                    # Check if it's R code (look for common R patterns)
                    if self._is_r_code(code_text):
                        if current_section:
                            current_section['code_block'] = code_text
                        else:
                            # Create a section for standalone code
                            sections.append({
                                'section_title': 'Code Example',
                                'text_chunk': '',
                                'code_block': code_text
                            })

            elif element.name == 'p':
                # Text paragraph
                text = element.get_text(strip=True)
                if text and current_section:
                    if current_section['text_chunk']:
                        current_section['text_chunk'] += ' ' + text
                    else:
                        current_section['text_chunk'] = text

        # Don't forget the last section
        if current_section and (current_section['text_chunk'].strip() or current_section['code_block']):
            sections.append(current_section)

        return sections

    def _is_r_code(self, code_text: str) -> bool:
        """Check if code block contains R code."""
        r_indicators = [
            'ggplot', 'library(', '<-', 'function(',
            'data.frame', 'read.csv', 'aes(', 'geom_'
        ]
        code_lower = code_text.lower()
        return any(indicator in code_lower for indicator in r_indicators)

    def extract_code_blocks(self, soup: BeautifulSoup) -> List[str]:
        """Extract all code blocks from the page."""
        code_blocks = []

        # Find all pre and code blocks
        for pre in soup.find_all('pre'):
            code = pre.get_text()
            if code.strip():
                code_blocks.append(code)

        # Also check for code tags that might contain R code
        for code_tag in soup.find_all('code'):
            # Skip if it's inside a pre (already captured)
            if code_tag.find_parent('pre'):
                continue

            code = code_tag.get_text()
            if code.strip() and self._is_r_code(code):
                code_blocks.append(code)

        return code_blocks

    def process_chapter(self, url: str) -> List[Dict]:
        """Process a single chapter and extract all data."""
        print(f"Processing: {url}")
        soup = self.fetch_page(url)

        if not soup:
            return []

        chapter_title = self.extract_chapter_title(soup)
        sections = self.extract_sections(soup)

        # Structure the data
        chapter_data = []

        for section in sections:
            data_entry = {
                'chapter_title': chapter_title,
                'section_title': section['section_title'],
                'url': url,
                'text_chunk': section['text_chunk'],
                'code_block': section['code_block']
            }
            chapter_data.append(data_entry)

        # If no sections were found, create at least one entry with chapter info
        if not chapter_data:
            # Try to extract all paragraphs as a single text chunk
            paragraphs = soup.find_all('p')
            text_content = ' '.join([p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)])

            code_blocks = self.extract_code_blocks(soup)

            chapter_data.append({
                'chapter_title': chapter_title,
                'section_title': 'Main Content',
                'url': url,
                'text_chunk': text_content,
                'code_block': code_blocks[0] if code_blocks else None
            })

        return chapter_data

    def find_chapter_urls(self, start_url: Optional[str] = None) -> List[str]:
        """Find all chapter URLs from the book index or sitemap."""
        if start_url is None:
            start_url = self.BASE_URL

        soup = self.fetch_page(start_url)
        if not soup:
            return []

        chapter_urls = []

        # Look for links to HTML pages (chapters)
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(start_url, href)

            # Check if it's a chapter page (HTML file in the book directory)
            if 'info201-book' in full_url and href.endswith('.html'):
                if full_url not in chapter_urls:
                    chapter_urls.append(full_url)

        return chapter_urls

    def ingest_chapters(self, urls: List[str]) -> List[Dict]:
        """Ingest multiple chapters."""
        all_data = []

        for url in urls:
            chapter_data = self.process_chapter(url)
            all_data.extend(chapter_data)

            # add a small delay
            time.sleep(1)

        self.extracted_data = all_data
        return all_data

    def save_to_json(self, filename: str = 'info201_data.json'):
        """Save extracted data to JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.extracted_data, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(self.extracted_data)} entries to {filename}")

    def save_to_structured_format(self, filename: str = 'info201_structured.json'):
        """Save in the exact format specified in the task."""
        structured_data = []

        for entry in self.extracted_data:
            structured_entry = {
                'chapter_title': entry['chapter_title'],
                'section_title': entry['section_title'],
                'url': entry['url'],
                'text_chunk': entry['text_chunk'],
                'code_block': entry['code_block']
            }
            structured_data.append(structured_entry)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(structured_data, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(structured_data)} entries to {filename}")


def main():
    """Main function to run the ingestion pipeline."""
    print("Starting Ingestion Pipeline...")

    # Initialize the ingestion class
    ingestion = Info201Ingestion()

    # Try to find all chapters, or use a predefined list
    print("\nAttempting to find all chapter URLs...")
    chapter_urls = ingestion.find_chapter_urls()


    print(f"Found {len(chapter_urls)} chapters")

    # Ingest all chapters
    print("\nIngesting chapters...")
    data = ingestion.ingest_chapters(chapter_urls)

    # Save to structured format
    print("\nSaving data...")
    ingestion.save_to_structured_format('info201_data.json')

    print(f"\nIngestion complete! Processed {len(data)} data entries from {len(chapter_urls)} chapters.")


if __name__ == "__main__":
    main()

