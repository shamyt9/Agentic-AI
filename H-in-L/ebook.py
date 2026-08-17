import os
import json
from typing import TypedDict, List, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import markdown
import pdfkit  # For PDF conversion
from datetime import datetime

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# ============ STATE ============
def reducer(existing: list, new: list) -> list:
    if existing is None:
        return new
    return existing + new

class Chapter(TypedDict):
    number: int
    title: str
    content: str
    approved: bool
    feedback: str

class EBookState(TypedDict):
    topic: str
    subtitle: str
    author: str
    total_chapters: int
    chapters: Annotated[List[Chapter], reducer]
    current_chapter: int
    current_content: str
    feedback: str
    approved: bool
    final_ebook_md: str
    final_ebook_html: str
    revision_count: int
    status: str

# ============ NODES ============

# Node 1: Chapter Planner (Enhanced)
def chapter_planner(state: EBookState):
    print("\n📚 Planning professional e-book structure...")
    
    prompt = f"""
    Create a comprehensive e-book plan for: {state['topic']}
    
    Subtitle: {state.get('subtitle', 'A Complete Guide')}
    
    Generate 8-12 chapter titles with descriptions.
    Each chapter should flow logically into the next.
    
    Return ONLY a JSON array:
    ["Chapter 1: Introduction to Topic", "Chapter 2: Core Concepts", ...]
    
    Make titles professional and compelling.
    """
    
    messages = [
        SystemMessage(content="You are a professional book planner. Create structured, logical chapter outlines."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    
    try:
        clean = response.content.strip().replace("```json", "").replace("```", "")
        titles = json.loads(clean)
        
        chapters = []
        for i, title in enumerate(titles, 1):
            chapters.append({
                "number": i,
                "title": title,
                "content": "",
                "approved": False,
                "feedback": ""
            })
        
        print(f"   ✅ {len(chapters)} chapters planned")
        return {
            "chapters": chapters,
            "total_chapters": len(chapters),
            "current_chapter": 1,
            "status": "planned"
        }
    except:
        print("   ⚠️ Using fallback structure")
        default_titles = [
            f"Chapter {i}: Understanding {state['topic']}" 
            for i in range(1, 6)
        ]
        chapters = [{"number": i, "title": t, "content": "", "approved": False, "feedback": ""} 
                   for i, t in enumerate(default_titles, 1)]
        return {
            "chapters": chapters,
            "total_chapters": len(chapters),
            "current_chapter": 1,
            "status": "planned"
        }

# Node 2: Professional Chapter Writer
def chapter_writer(state: EBookState):
    current = state['current_chapter']
    chapter = state['chapters'][current - 1]
    
    print(f"\n✍️ Writing Chapter {current}: {chapter['title']}")
    
    # Get previous chapters for context
    prev_chapters = []
    for i in range(current - 1):
        if i < len(state['chapters']) and state['chapters'][i]['approved']:
            prev_chapters.append(state['chapters'][i]['title'])
    
    prev_context = "\n".join(prev_chapters) if prev_chapters else "This is the first chapter."
    
    prompt = f"""
    Write Chapter {current} of the e-book: "{state['topic']}"
    
    Chapter Title: {chapter['title']}
    Previous Chapter Context: {prev_context}
    
    REQUIREMENTS:
    1. Start with a compelling introduction
    2. Use proper Markdown formatting:
       - # Main Title (only chapter title)
       - ## Subheadings for major sections
       - ### Sub-subheadings for detailed points
       - **bold** for emphasis
       - *italic* for terms
       - Bullet points for lists
       - Numbered lists for steps
    3. Include real-world examples
    4. Add practical tips and actionable insights
    5. End with a summary or key takeaways
    6. Length: 600-800 words
    7. Professional, engaging, educational tone
    
    Return ONLY the Markdown formatted content.
    """
    
    messages = [
        SystemMessage(content="You are a professional author. Write engaging, well-structured e-book chapters."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    content = response.content.strip()
    
    print(f"   📝 Chapter {current} complete ({len(content)} chars)")
    
    chapters = state.get('chapters', [])
    if chapters and current <= len(chapters):
        chapters[current - 1]['content'] = content
    
    return {
        "chapters": chapters,
        "current_content": content,
        "status": "written"
    }

# Node 3: Human Review (with formatted preview)
def human_review(state: EBookState):
    current = state['current_chapter']
    chapter = state['chapters'][current - 1]
    
    print("\n" + "="*80)
    print(f"📖 REVIEW CHAPTER {current}: {chapter['title']}")
    print("="*80)
    
    # Show preview with proper formatting
    content_preview = chapter['content'][:800] + ("..." if len(chapter['content']) > 800 else "")
    
    # Render markdown preview (simple version)
    print("\n📄 PREVIEW (Formatted):")
    print("-"*80)
    print(content_preview)
    print("-"*80)
    
    print("\n📝 Options:")
    print("   [A] Approve - Chapter is perfect")
    print("   [R] Reject with feedback - Needs revision")
    print("   [S] Skip - Auto-approve (for testing)")
    
    choice = input("\n👉 Your choice (A/R/S): ").strip().upper()
    
    if choice == "A":
        chapters = state['chapters']
        chapters[current - 1]['approved'] = True
        chapters[current - 1]['feedback'] = ""
        
        print(f"\n✅ Chapter {current} approved!")
        
        all_done = all(c['approved'] for c in chapters)
        if all_done:
            return {"chapters": chapters, "approved": True, "status": "completed"}
        else:
            return {
                "chapters": chapters,
                "approved": True,
                "current_chapter": current + 1,
                "status": "next"
            }
    
    elif choice == "R":
        feedback = input("\n💬 Enter feedback for revision: ")
        
        chapters = state['chapters']
        chapters[current - 1]['feedback'] = feedback
        chapters[current - 1]['approved'] = False
        
        print(f"\n🔄 Chapter {current} sent for revision")
        return {
            "chapters": chapters,
            "approved": False,
            "feedback": feedback,
            "status": "revision_needed"
        }
    
    else:
        chapters = state['chapters']
        chapters[current - 1]['approved'] = True
        chapters[current - 1]['feedback'] = ""
        
        all_done = all(c['approved'] for c in chapters)
        if all_done:
            return {"chapters": chapters, "approved": True, "status": "completed"}
        else:
            return {
                "chapters": chapters,
                "approved": True,
                "current_chapter": current + 1,
                "status": "next"
            }

# Node 4: AI Re-writer
def ai_rewriter(state: EBookState):
    current = state['current_chapter']
    chapter = state['chapters'][current - 1]
    
    print(f"\n🔄 Rewriting Chapter {current} based on feedback...")
    
    prompt = f"""
    Rewrite this chapter based on the feedback provided.
    
    Chapter Title: {chapter['title']}
    
    Current Content:
    {chapter['content']}
    
    Feedback: {chapter['feedback']}
    
    Requirements:
    - Address ALL feedback points
    - Maintain professional formatting (Markdown)
    - Keep the same structure and length
    - Return ONLY the revised Markdown content
    """
    
    messages = [
        SystemMessage(content="You are a professional writer who excels at incorporating feedback."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    revised = response.content.strip()
    
    chapters = state['chapters']
    chapters[current - 1]['content'] = revised
    chapters[current - 1]['feedback'] = ""
    
    print(f"   ✅ Chapter {current} revised")
    
    return {
        "chapters": chapters,
        "current_content": revised,
        "revision_count": state.get("revision_count", 0) + 1,
        "status": "revised"
    }

# Node 5: Professional E-Book Compiler + Formatter
def final_compiler(state: EBookState):
    print("\n📚 Compiling professional e-book...")
    
    chapters = state['chapters']
    
    # ============ COVER PAGE ============
    cover = f"""
# {state['topic']}

## {state.get('subtitle', 'A Complete Guide')}

---

**Author:** {state.get('author', 'AI Generated')}

**Date:** {datetime.now().strftime('%B %d, %Y')}

**Version:** 1.0

---

*This e-book is generated using AI with human review*
*All rights reserved*

---
"""
    
    # ============ TABLE OF CONTENTS ============
    toc = """
## Table of Contents

"""
    for ch in chapters:
        if ch['approved']:
            toc += f"**Chapter {ch['number']}:** {ch['title']}  \n"
    
    toc += "\n---\n\n"
    
    # ============ INTRODUCTION ============
    intro = f"""
## Introduction

Welcome to "{state['topic']}". This comprehensive guide covers everything you need to know.

**What You'll Learn:**
"""
    for ch in chapters:
        if ch['approved']:
            intro += f"- Chapter {ch['number']}: {ch['title']}\n"
    
    intro += "\n---\n\n"
    
    # ============ CHAPTERS ============
    chapters_content = ""
    for ch in chapters:
        if ch['approved'] and ch['content']:
            chapters_content += f"\n\n---\n\n"
            chapters_content += f"# Chapter {ch['number']}: {ch['title']}\n\n"
            chapters_content += ch['content']
            chapters_content += "\n\n---\n\n"
    
    # ============ CONCLUSION ============
    conclusion = f"""
## Conclusion

Congratulations! You've completed "{state['topic']}".

**Key Takeaways:**
- Understanding of core concepts
- Practical knowledge and skills
- Resources for further learning

---
*Thank you for reading!*
"""
    
    # ============ FULL E-BOOK ============
    full_ebook = cover + toc + intro + chapters_content + conclusion
    
    # Add page breaks and proper formatting
    full_ebook = full_ebook.replace("\n\n", "\n\n")  # Maintain spacing
    
    print(f"   ✅ E-Book compiled ({len(full_ebook)} chars)")
    
    return {
        "final_ebook_md": full_ebook,
        "status": "compiled"
    }

# Node 6: Export Formatter (HTML + CSS for professional look)
def exporter(state: EBookState):
    print("\n🎨 Creating professional HTML version...")
    
    md_content = state['final_ebook_md']
    
    # Professional CSS
    css = """
    <style>
        body {
            font-family: 'Georgia', serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 40px;
            line-height: 1.6;
            color: #333;
        }
        h1 {
            font-size: 32px;
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            margin-top: 40px;
        }
        h2 {
            font-size: 24px;
            color: #2c3e50;
            border-bottom: 2px solid #ecf0f1;
            padding-bottom: 8px;
            margin-top: 30px;
        }
        h3 {
            font-size: 20px;
            color: #34495e;
            margin-top: 25px;
        }
        p {
            margin-bottom: 15px;
        }
        ul, ol {
            margin-bottom: 15px;
            padding-left: 30px;
        }
        li {
            margin-bottom: 5px;
        }
        .cover {
            text-align: center;
            margin-bottom: 50px;
            padding: 40px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        .cover h1 {
            font-size: 48px;
            border: none;
            color: #2c3e50;
        }
        .toc {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin: 30px 0;
        }
        .page-break {
            page-break-after: always;
            border-top: 1px dashed #ccc;
            margin: 40px 0;
        }
        @media print {
            body { margin: 0; padding: 20px; }
            .page-break { border: none; }
        }
    </style>
    """
    
    # Convert Markdown to HTML
    html_content = markdown.markdown(md_content, extensions=['extra', 'codehilite'])
    
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>{state['topic']}</title>
        {css}
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # Save files
    with open("ebook.md", "w", encoding="utf-8") as f:
        f.write(md_content)
    
    with open("ebook.html", "w", encoding="utf-8") as f:
        f.write(full_html)
    
    print(f"   ✅ E-Book saved as HTML and Markdown")
    print(f"   📄 ebook.md - Markdown version")
    print(f"   🌐 ebook.html - Professional HTML version")
    
    return {
        "final_ebook_html": full_html,
        "status": "exported"
    }

# ============ ROUTING ============

def route_after_review(state: EBookState) -> str:
    status = state.get('status', '')
    
    if status == "completed":
        return "final_compiler"
    elif status == "revision_needed":
        return "ai_rewriter"
    elif status == "next":
        current = state.get('current_chapter', 1)
        chapters = state.get('chapters', [])
        if current <= len(chapters):
            return "chapter_writer"
        else:
            return "final_compiler"
    return "final_compiler"

def route_after_rewriter(state: EBookState) -> str:
    return "human_review"

# ============ BUILD GRAPH ============

builder = StateGraph(EBookState)

builder.add_node("chapter_planner", chapter_planner)
builder.add_node("chapter_writer", chapter_writer)
builder.add_node("human_review", human_review)
builder.add_node("ai_rewriter", ai_rewriter)
builder.add_node("final_compiler", final_compiler)
builder.add_node("exporter", exporter)

builder.add_edge(START, "chapter_planner")
builder.add_edge("chapter_planner", "chapter_writer")
builder.add_edge("chapter_writer", "human_review")

builder.add_conditional_edges("human_review", route_after_review, {
    "chapter_writer": "chapter_writer",
    "ai_rewriter": "ai_rewriter",
    "final_compiler": "final_compiler"
})

builder.add_conditional_edges("ai_rewriter", route_after_rewriter, {
    "human_review": "human_review"
})

builder.add_edge("final_compiler", "exporter")
builder.add_edge("exporter", END)

# ============ CHECKPOINTING ============
memory = MemorySaver()
app = builder.compile(checkpointer=memory)

# ============ RUN ============

print("\n" + "="*80)
print("📚 PROFESSIONAL E-BOOK GENERATOR")
print("="*80)

config = {"configurable": {"thread_id": "ebook_pro_1"}}

initial_state = {
    "topic": "Artificial Intelligence: A Practical Guide",
    "subtitle": "From Basics to Real-World Applications",
    "author": "AI Expert",
    "total_chapters": 0,
    "chapters": [],
    "current_chapter": 1,
    "current_content": "",
    "feedback": "",
    "approved": False,
    "final_ebook_md": "",
    "final_ebook_html": "",
    "revision_count": 0,
    "status": "started"
}

result = app.invoke(initial_state, config)

print("\n" + "="*80)
print("✅ E-BOOK GENERATION COMPLETE!")
print("="*80)

print("\n📊 STATISTICS:")
print(f"   📚 Chapters: {len(result['chapters'])}")
print(f"   ✅ Approved: {sum(1 for ch in result['chapters'] if ch['approved'])}")
print(f"   🔄 Revisions: {result.get('revision_count', 0)}")
print(f"   📝 Total Words: ~{sum(len(ch['content'].split()) for ch in result['chapters'] if ch['content'])}")

print("\n📁 OUTPUT FILES:")
print("   📄 ebook.md - Open in any markdown editor")
print("   🌐 ebook.html - Open in browser (professional format)")
print("\n   💡 Tip: Convert HTML to PDF using browser's 'Save as PDF'")

print("\n📖 PREVIEW First 500 chars:")
print("-"*80)
print(result['final_ebook_md'][:500] + "...")
print("-"*80)