import os
import json
from typing import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

# ============ LLM INIT ============
llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0,
   
)

# ============ STATE ============
class FeedbackState(TypedDict):
    feedback: str
    category: str
    urgency_score: int
    final_response: str

# ============ NODES ============

# Node 1: Classifier
def classifier_node(state: FeedbackState):
   print("\n" + "="*60)
   print("🤖 Agent 1: Classifying Feedback and Finding URGENCY Score.... ")
   print("="*60 + "\n")
    
   prompt = f"""
    Analyze this customer feedback and return ONLY a JSON object.
    system: You are a strict data extractor. NEVER add any extra text. NEVER explain. Return ONLY the exact format requested. Your output will be parsed by a machine. If you add extra text, the machine will break.
    Rules:
    - category: "complaint" (if problem/bug/issue), "suggestion" (if improvement/feature), "spam" (if fake/promotional)
    - urgency_score: 1-10 (1=low, 10=critical)
    Feedback: {state['feedback']}  
    Return format:
    {{"category": "complaint", "urgency_score": 8}}  
    No extra text/comma/colon/dot/singlequote etc. just exact format.
    """

   response = llm.invoke(prompt)
    
   try:
        # Clean response (remove markdown if any)
        clean = response.content.strip()
        data = json.loads(clean)
        category = data.get("category", "general")
        urgency = data.get("urgency_score", 5)
   except:
        category = "general"
        urgency = 5
    
   print(f"   → Category: {category}, Urgency: {urgency}/10")
   return {"category": category, "urgency_score": urgency}


def escalate_node(state:FeedbackState):
   print("\n" + "="*60)
   print("🤖 Agent 2: Escalating to Senior Administration.... ")
   print("="*60 + "\n")
   
   prompt = f""" Write a professional escalation email to the Senior Support Manager.
                 Customer Feedback: {state['feedback']}
                 Urgency Score: {state['urgency_score']}/10
                 Format: Brief email with:
                  - Subject line
                  - Issue summary
                  - Recommended action
            """
   messages=[SystemMessage(content="You are a professional support manager. Write concise, professional emails."),HumanMessage(content=prompt)]
   
   response=llm.invoke(messages)
   
   return {"final_response":response.content}
 
 
def support_node(state:FeedbackState):
  print("\n"+"="*60)
  print("Agent 3: Providing Support Message....")
  print("\n"+"="*60)
  
  prompt=f"""
        Role: You are an expert Customer Support Executive.
        Task: Write a polite and real support reply for the given feedback.
        feedback: {state['feedback']}
        format: Use proper response format according to the given feedback keep it short to the point and either in bullet point or steps wise if needed.
  """
  messages=[SystemMessage("You are an expert Customer Support Executive. Follow the exact user input and don't hallucinate to add content from your side."),
            HumanMessage(prompt)]
  
  response=llm.invoke(messages)
  
  return {"final_response",response.content}


def product_node(state:FeedbackState):
  print("\n"+"="*60)
  print("Agent 4: Creating Product Requirement.......")
  print("\n"+"="*60)
  
    
  prompt = f"""
            Convert this customer suggestion into a Product Requirement Document (PRD) summary.

       Feedback: {state['feedback']}

        Format:
        - Feature Name
        - Problem Statement
        - Proposed Solution
        - Expected Impact
        """
    
  messages = [
        SystemMessage(content="You are a product manager. Create clear, actionable PRD summaries."),
        HumanMessage(content=prompt)
    ]
    
  response = llm.invoke(messages)
  return {"final_response": response.content}



def reject_node(state:FeedbackState):
  print("\n"+"="*60)
  print("Agent 5: Rejecting the spam.......")
  print("\n"+"="*60)

    
  prompt = f""" Write a short rejection message for this spam feedback.
                Feedback: {state['feedback']}
                Keep it professional but firm.
                """
    
  messages = [
        SystemMessage(content="You are a professional moderator. Reject spam politely but firmly."),
        HumanMessage(content=prompt)
    ]
    
  response = llm.invoke(messages)
  return {"final_response": response.content}

  
  
# ROUTE DECISION

def route_decision(state:FeedbackState)->str:
  """Deciding next node based on category and urgency"""
  category=(state.get("category","general")).lower()
  urgency=state.get("urgency_score",5)
  
  print(f"\n Routing Decision category: {category} and Urgency_Score: {urgency}")
  
  # condition 1 urgent complaint escalate
  
  if(category=="complaint",urgency>=7):
    print("\n Route to Escalate")
    return "escalate_node"
  elif category == "complaint":
        print("   → Route to: SUPPORT")
        return "support_node"
    
  elif category == "suggestion":
        print("   → Route to: PRODUCT TEAM")
        return "product_node"
    
  else:
        print("   → Route to: REJECT")
        return "reject_node"
  
builder=StateGraph(FeedbackState)

# Add nodes
builder.add_node("classifier_node", classifier_node)
builder.add_node("escalate_node", escalate_node)
builder.add_node("support_node", support_node)
builder.add_node("product_node", product_node)
builder.add_node("reject_node", reject_node)
  
builder.add_edge(START, "classifier_node")

  
builder.add_conditional_edges(
    "classifier_node",
    route_decision,
    {
        "escalate_node": "escalate_node",
        "support_node": "support_node",
        "product_node": "product_node",
        "reject_node": "reject_node"
    }
)  

builder.add_edge("escalate_node", END)
builder.add_edge("support_node", END)
builder.add_edge("product_node", END)
builder.add_edge("reject_node", END)


app=builder.compile()

print("\n" + "="*60)
print("🤖 CUSTOMER FEEDBACK CLASSIFIER (Conditional Routing Demo)")
print("="*60 + "\n")

# Test Case 1: Urgent Complaint
test1 = {
    "feedback": "Your app crashes every time I try to make a payment. I've lost money and I need this fixed IMMEDIATELY!"
}

print("📝 TEST 1: Urgent Complaint")
print("-"*50)
result1 = app.invoke(test1)
print("\n📌 FINAL OUTPUT:")
print(result1['final_response'])
print("\n" + "-"*50 + "\n")