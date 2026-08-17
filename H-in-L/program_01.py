import os
from typing import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# ============ STATE ============
class BlogState(TypedDict):
    topic: str
    draft: str
    human_feedback: str
    approved: bool
    final_post: str
    revision_count: int

# ============ NODES ============

# Node 1: AI Writer - Draft generate karo
def ai_writer(state: BlogState):
    print("✍️ AI: Writing draft...")
    
    prompt = f"""
    Write a short blog post (100-150 words) on this topic:
    Topic: {state['topic']}
    
    Make it engaging, informative, and well-structured.
    Return ONLY the blog post.
    """
    
    messages = [
        SystemMessage(content="You are a professional blog writer."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    draft = response.content.strip()
    
    print(f"   📝 Draft created ({len(draft)} chars)")
    return {"draft": draft, "revision_count": state.get("revision_count", 0)}

# Node 2: Human Review - Insaan se feedback lo
def human_review(state: BlogState):
    print("\n" + "="*60)
    print("👤 HUMAN REVIEW REQUIRED!")
    print("="*60)
    
    print("\n📄 CURRENT DRAFT:")
    print("-"*40)
    print(state['draft'])
    print("-"*40)
    
    # Simulate human input (in production, this would be a web UI)
    print("\n📝 Options:")
    print("1. Approve (A)")
    print("2. Reject with feedback (R)")
    print("3. Reject without feedback (X)")
    
    choice = input("\n👉 Your choice (A/R/X): ").strip().upper()
    
    if choice == "A":
        return {"approved": True, "human_feedback": ""}
    
    elif choice == "R":
        feedback = input("\n💬 Enter your feedback for improvement: ")
        return {"approved": False, "human_feedback": feedback}
    
    else:
        return {"approved": False, "human_feedback": "Please improve the quality"}

# Node 3: AI Re-writer - Feedback ke hisaab se revise karo
def ai_rewriter(state: BlogState):
    print("🔄 AI: Revising draft based on feedback...")
    
    prompt = f"""
    Original Topic: {state['topic']}
    
    Current Draft:
    {state['draft']}
    
    Editor Feedback:
    {state['human_feedback']}
    
    Please revise the draft based on the feedback above.
    Keep the same length (100-150 words).
    Return ONLY the revised blog post.
    """
    
    messages = [
        SystemMessage(content="You are a professional blog writer who takes feedback seriously."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    revised_draft = response.content.strip()
    
    # Update revision count
    revision_count = state.get("revision_count", 0) + 1
    
    print(f"   📝 Revised draft ready (Revision #{revision_count})")
    return {"draft": revised_draft, "revision_count": revision_count}

# Node 4: Finalize - Final output generate karo
def finalize(state: BlogState):
    print("✅ AI: Finalizing blog post...")
    
    prompt = f"""
    Topic: {state['topic']}
    Final Approved Draft: {state['draft']}
    
    Format this as a final blog post with:
    - Title
    - Introduction
    - Body (2-3 paragraphs)
    - Conclusion
    
    Return ONLY the formatted blog post.
    """
    
    messages = [
        SystemMessage(content="You are a professional content formatter."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    final = response.content.strip()
    
    print("   ✅ Final post ready!")
    return {"final_post": final}

# ============ CONDITIONAL ROUTING ============

def route_after_review(state: BlogState) -> str:
    """Decide next step based on human review"""
    
    if state.get("approved", False):
        print("\n✅ Approved! Moving to finalization...")
        return "finalize"
    
    else:
        revision_count = state.get("revision_count", 0)
        
        # Max 3 revisions allowed
        if revision_count >= 3:
            print("\n⚠️ Max revisions reached! Forcing approval...")
            return "finalize"
        
        print("\n🔄 Rejected! Sending back for revision...")
        return "ai_rewriter"

# ============ BUILD GRAPH ============

builder = StateGraph(BlogState)

# Add nodes
builder.add_node("ai_writer", ai_writer)
builder.add_node("human_review", human_review)
builder.add_node("ai_rewriter", ai_rewriter)
builder.add_node("finalize", finalize)

# Add edges
builder.add_edge(START, "ai_writer")
builder.add_edge("ai_writer", "human_review")

# Conditional edge (Main Magic!)
builder.add_conditional_edges(
    "human_review",
    route_after_review,
    {
        "finalize": "finalize",
        "ai_rewriter": "ai_rewriter"
    }
)

# Loop: ai_rewriter → human_review (phir se review)
builder.add_edge("ai_rewriter", "human_review")

# Finalize → END
builder.add_edge("finalize", END)

# Compile
app = builder.compile()

# ============ RUN ============

print("\n" + "="*60)
print("🤖 HUMAN-IN-THE-LOOP BLOG GENERATOR")
print("="*60 + "\n")

result = app.invoke({
    "topic": "Why Morning Coffee is the Best Part of the Day",
    "draft": "",
    "human_feedback": "",
    "approved": False,
    "final_post": "",
    "revision_count": 0
})

print("\n" + "="*60)
print("🎉 FINAL OUTPUT")
print("="*60)
print("\n📌 FINAL BLOG POST:\n")
print(result['final_post'])
print("\n" + "="*60)
print(f"📊 Total Revisions: {result['revision_count']}")