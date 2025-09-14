import streamlit as st
import asyncio
import json
from datetime import datetime
from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from dotenv import load_dotenv
load_dotenv()

# Import your research modules
try:
    #from research_agent_partial import agent
    #rom state_scope import AgentState
    # Import the final report generation function
    from utils import get_today_str
    from prompts import final_report_generation_prompt
    from langchain.chat_models import init_chat_model
except ImportError as e:
    st.error(f"Error importing research modules: {e}")
    st.stop()

def initialize_session_state():
    """Initialize session state variables."""
    if 'research_state' not in st.session_state:
        st.session_state.research_state = None
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    if 'current_stage' not in st.session_state:
        st.session_state.current_stage = 'initial'  # initial, clarification, research, final_report, complete
    if 'research_results' not in st.session_state:
        st.session_state.research_results = None
    if 'system_messages' not in st.session_state:
        st.session_state.system_messages = []
    if 'supervisor_messages' not in st.session_state:
        st.session_state.supervisor_messages = []
    if 'clarification_question' not in st.session_state:
        st.session_state.clarification_question = None
    if 'awaiting_clarification' not in st.session_state:
        st.session_state.awaiting_clarification = False
    if 'research_brief' not in st.session_state:
        st.session_state.research_brief = None
    if 'final_report' not in st.session_state:
        st.session_state.final_report = None
    # Add flags to prevent duplicate processing
    if 'processing_clarification' not in st.session_state:
        st.session_state.processing_clarification = False
    if 'processing_research' not in st.session_state:
        st.session_state.processing_research = False
    if 'processing_final_report' not in st.session_state:
        st.session_state.processing_final_report = False

def format_message_content(message) -> str:
    """Format message content for display."""
    if hasattr(message, 'content'):
        content = str(message.content)
        # Truncate very long content
        if len(content) > 1000:
            return content[:1000] + "... (truncated)"
        return content
    return str(message)

def display_message_history(messages: List, title: str, key_prefix: str):
    """Display a list of messages in an expandable section."""
    if not messages:
        return
    
    with st.expander(f"{title} ({len(messages)} messages)", expanded=False):
        for i, msg in enumerate(messages):
            msg_type = type(msg).__name__
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            # Color coding for different message types
            if isinstance(msg, HumanMessage):
                st.markdown(f"**👤 Human [{timestamp}]:**")
                st.info(format_message_content(msg))
            elif isinstance(msg, AIMessage):
                st.markdown(f"**🤖 AI [{timestamp}]:**")
                st.success(format_message_content(msg))
                # Show tool calls if present
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    with st.expander("Tool Calls", expanded=False):
                        for j, tool_call in enumerate(msg.tool_calls):
                            st.json(tool_call)
            elif isinstance(msg, SystemMessage):
                st.markdown(f"**⚙️ System [{timestamp}]:**")
                st.warning(format_message_content(msg))
            elif isinstance(msg, ToolMessage):
                st.markdown(f"**🔧 Tool ({msg.name}) [{timestamp}]:**")
                st.code(format_message_content(msg), language="text")
            else:
                st.markdown(f"**📄 {msg_type} [{timestamp}]:**")
                st.text(format_message_content(msg))

# Async workflow functions
async def run_clarification_step(messages: List):
    """Run just the clarification step to check if more info is needed."""
    try:
        from research_agent_scope import clarify_with_user  # Verify this import
        
        # Create proper state structure - match your AgentState exactly
        state = {
            "messages": messages,
            "research_brief": "",  # Add required fields
            "notes": [],
            "research_iterations": 0,
            "supervisor_messages": [],
            # Add any other fields your AgentState requires
        }
        
        print(f"DEBUG: Running clarification with {len(messages)} messages")  # Debug log
        
        # Make sure this is the right function call
        result = clarify_with_user(state)
        
        print(f"DEBUG: Clarification result type: {type(result)}")  # Debug log
        print(f"DEBUG: Clarification result: {result}")  # Debug log
        
        return result
        
    except ImportError as e:
        st.error(f"Import error in clarification step: {e}")
        return None
    except Exception as e:
        st.error(f"Error in clarification step: {e}")
        print(f"DEBUG: Exception details: {str(e)}")  # Debug log
        return None

async def run_supervisor_workflow(state_dict):
    """Run just the supervisor part of the workflow."""
    try:
        from multi_agent_supervisor_st import supervisor_agent
        
        # Run the supervisor workflow with the prepared state
        result = await supervisor_agent.ainvoke(state_dict)
        return result
        
    except Exception as e:
        st.error(f"Error running supervisor workflow: {e}")
        return None

async def run_final_report_generation(state_dict):
    """Generate the final report from research findings."""
    try:
        # Initialize the writer model
        writer_model = init_chat_model(model="openai:gpt-4.1", max_tokens=32000)
        
        notes = state_dict.get("notes", [])
        findings = "\n".join(notes)

        final_report_prompt = final_report_generation_prompt.format(
            research_brief=state_dict.get("research_brief", ""),
            findings=findings,
            date=get_today_str()
        )
        
        final_report = await writer_model.ainvoke([HumanMessage(content=final_report_prompt)])
        
        return {
            "final_report": final_report.content,
            "messages": [f"Final report generated with {len(notes)} research findings integrated."],
        }
        
    except Exception as e:
        st.error(f"Error generating final report: {e}")
        return None

def run_async_clarification(messages: List):
    """Wrapper to run async clarification step in Streamlit."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, run_clarification_step(messages))
                return future.result()
        else:
            return asyncio.run(run_clarification_step(messages))
    except Exception as e:
        try:
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(run_clarification_step(messages))
        finally:
            new_loop.close()

def run_async_research_brief(messages: List):
    """Generate research brief synchronously."""
    try:
        from research_agent_scope import write_research_brief
        
        # Create state with messages
        state = {"messages": messages}
        
        # Run the research brief generation directly (synchronous)
        result = write_research_brief(state)
        return result
        
    except Exception as e:
        st.error(f"Error in research brief step: {e}")
        return None

def run_async_supervisor(state_dict):
    """Wrapper to run async supervisor workflow in Streamlit."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, run_supervisor_workflow(state_dict))
                return future.result()
        else:
            return asyncio.run(run_supervisor_workflow(state_dict))
    except Exception as e:
        try:
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(run_supervisor_workflow(state_dict))
        finally:
            new_loop.close()

def run_async_final_report(state_dict):
    """Wrapper to run async final report generation in Streamlit."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, run_final_report_generation(state_dict))
                return future.result()
        else:
            return asyncio.run(run_final_report_generation(state_dict))
    except Exception as e:
        try:
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(run_final_report_generation(state_dict))
        finally:
            new_loop.close()

def safe_get_command_update(command_obj):
    """Safely extract update data from a Command object."""
    if not hasattr(command_obj, 'update'):
        return None
    
    update_attr = getattr(command_obj, 'update', None)
    
    # If it's already a dictionary, return it
    if isinstance(update_attr, dict):
        return update_attr
    
    # If it's a callable method, try to call it
    if callable(update_attr):
        try:
            result = update_attr()
            if isinstance(result, dict):
                return result
        except Exception as e:
            st.error(f"Error calling update method: {e}")
    
    return None

def process_clarification_result(clarification_result):
    """Process the result from clarification step and update session state accordingly."""
    
    # Add more detailed debugging
    print(f"DEBUG: Processing clarification result: {clarification_result}")
    print(f"DEBUG: Result type: {type(clarification_result)}")
    
    if clarification_result is None:
        st.error("Clarification result is None")
        return False
        
    # Check what attributes the result actually has
    if hasattr(clarification_result, '__dict__'):
        print(f"DEBUG: Result attributes: {clarification_result.__dict__}")
    
    # More robust checking for goto attribute
    goto_value = None
    if hasattr(clarification_result, 'goto'):
        goto_value = clarification_result.goto
    elif isinstance(clarification_result, dict) and 'goto' in clarification_result:
        goto_value = clarification_result['goto']
    
    print(f"DEBUG: goto_value: {goto_value}")
    
    if goto_value is None:
        st.error("No 'goto' attribute found in clarification result")
        # You might want to proceed anyway or handle this differently
        return generate_research_brief()  # Skip clarification if no goto
    
    # Check the actual values your system uses - these might be different
    if goto_value == "__end__":  # Verify this is the right condition
        # Clarification needed
        st.session_state.current_stage = 'clarification'
        st.session_state.awaiting_clarification = True
        
        # Extract clarification question from update using safe method
        update_data = safe_get_command_update(clarification_result)
        if update_data and 'messages' in update_data:
            new_messages = update_data['messages']
            if new_messages:
                # Store the question and add to conversation history
                st.session_state.clarification_question = new_messages[-1].content
                st.session_state.conversation_history.extend(new_messages)
                print(f"DEBUG: Clarification question set: {st.session_state.clarification_question}")
        else:
            st.warning("No clarification question found in result")
        
        return True
        
    elif goto_value == "write_research_brief":  # Verify this is the right value
        # No clarification needed, proceed to generate research brief
        print("DEBUG: Proceeding directly to research brief")
        return generate_research_brief()
    
    else:
        st.warning(f"Unknown goto value: {goto_value}")
        # Default behavior - you might want to proceed or ask for clarification
        return generate_research_brief()

def generate_research_brief():
    """Generate research brief and proceed to research stage."""
    with st.spinner("Generating research brief..."):
        brief_result = run_async_research_brief(st.session_state.conversation_history)
        
        if brief_result:
            # write_research_brief returns a simple dictionary
            if isinstance(brief_result, dict):
                # Extract research brief
                if 'research_brief' in brief_result:
                    st.session_state.research_brief = brief_result['research_brief']
                
                # Extract supervisor messages
                if 'supervisor_messages' in brief_result:
                    st.session_state.supervisor_messages = brief_result['supervisor_messages']
                
                st.success("Research brief generated successfully!")
                st.info(f"Brief preview: {brief_result['research_brief'][:200]}...")
            else:
                st.error(f"Unexpected result type from write_research_brief: {type(brief_result)}")
                return False
            
            # Move to research stage
            st.session_state.current_stage = 'research'
            st.session_state.awaiting_clarification = False
            return True
        else:
            st.error("Failed to generate research brief.")
            return False

def handle_clarification_response(clarification_input):
    """Handle user's clarification response."""
    if st.session_state.processing_clarification:
        return
    
    st.session_state.processing_clarification = True
    
    try:
        # Add user's response to conversation
        st.session_state.conversation_history.append(HumanMessage(content=clarification_input))
        
        # Run clarification again to see if more info is needed
        clarification_result = run_async_clarification(st.session_state.conversation_history)
        
        if clarification_result:
            success = process_clarification_result(clarification_result)
            if success:
                st.rerun()
        else:
            st.error("Failed to process clarification response.")
    
    finally:
        st.session_state.processing_clarification = False

def debug_clarification_function():
    """Debug helper to understand what clarify_with_user actually does"""
    try:
        from research_agent_scope import clarify_with_user
        
        # Test with a simple message
        test_messages = [HumanMessage(content="What is machine learning?")]
        test_state = {"messages": test_messages}
        
        print("DEBUG: Testing clarification function...")
        result = clarify_with_user(test_state)
        print(f"DEBUG: Test result: {result}")
        print(f"DEBUG: Test result type: {type(result)}")
        if hasattr(result, '__dict__'):
            print(f"DEBUG: Test result attributes: {result.__dict__}")
            
        return result
    except Exception as e:
        print(f"DEBUG: Error testing clarification: {e}")
        return None

def start_research_with_debugging(research_question):
    """Enhanced version with better debugging"""
    
    # First, test the clarification function
    debug_result = debug_clarification_function()
    
    with st.spinner("Checking if clarification is needed..."):
        # Add initial question to conversation history
        st.session_state.conversation_history = [HumanMessage(content=research_question)]
        
        print(f"DEBUG: Starting research with question: {research_question}")
        
        # Run clarification step first
        clarification_result = run_async_clarification(st.session_state.conversation_history)
        
        print(f"DEBUG: Clarification step completed, result: {clarification_result}")
        
        if clarification_result:
            success = process_clarification_result(clarification_result)
            if success:
                print("DEBUG: Clarification processed successfully")
                st.rerun()
        else:
            st.error("Clarification step failed.")
            print("DEBUG: Clarification step returned None or failed")

def main():
    st.set_page_config(
        page_title="Multi-Agent Research System",
        page_icon="🔬",
        layout="wide"
    )
    
    st.title("🔬 Multi-Agent Research System")
    st.markdown("Enter your research question and let our AI agents conduct comprehensive research for you.")
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar for controls
    with st.sidebar:
        st.header("Research Control Panel")
        
        if st.button("🔄 Reset Session", help="Clear all data and start fresh"):
            # Clear all session state
            keys_to_delete = list(st.session_state.keys())
            for key in keys_to_delete:
                del st.session_state[key]
            initialize_session_state()
            st.rerun()
        
        st.markdown("---")
        st.markdown("**Current Stage:**")
        stage_colors = {
            'initial': '🟡',
            'clarification': '🟠', 
            'research': '🔵',
            'final_report': '🟣',
            'complete': '🟢'
        }
        st.markdown(f"{stage_colors.get(st.session_state.current_stage, '⚪')} {st.session_state.current_stage.title()}")
        
        # Debug info
        st.markdown("---")
        st.markdown("**Debug Info:**")
        st.text(f"Messages: {len(st.session_state.conversation_history)}")
        st.text(f"Awaiting clarification: {st.session_state.awaiting_clarification}")
        st.text(f"Processing: {st.session_state.processing_clarification}")
    
    # Main interface
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("Research Input")
        
        # Initial research question input
        if st.session_state.current_stage == 'initial':
            research_question = st.text_area(
                "Enter your research question:",
                placeholder="e.g., What are the latest developments in renewable energy technology?",
                height=100
            )
            
            if st.button("🚀 Start Research", disabled=not research_question.strip()):
                if research_question.strip():
                    with st.spinner("Checking if clarification is needed..."):
                        # Add initial question to conversation history
                        st.session_state.conversation_history = [HumanMessage(content=research_question)]
                        
                        # Run clarification step first
                        clarification_result = run_async_clarification(st.session_state.conversation_history)
                        
                        if clarification_result:
                            success = process_clarification_result(clarification_result)
                            if success:
                                st.rerun()
                        else:
                            st.error("Clarification step failed.")
        
        # Clarification stage - show AI's question and get user response
        elif st.session_state.current_stage == 'clarification':
            st.subheader("🤔 Clarification Needed")
            
            # Display the AI's clarification request
            if st.session_state.clarification_question:
                st.info(f"**AI:** {st.session_state.clarification_question}")
            
            # Only show input if not currently processing
            if not st.session_state.processing_clarification:
                # Get user's clarification response
                clarification_input = st.text_area(
                    "Please provide the requested clarification:",
                    placeholder="Enter your additional information here...",
                    height=100,
                    key="clarification_input"
                )
                
                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button("💬 Submit Clarification", disabled=not clarification_input.strip()):
                        if clarification_input.strip():
                            handle_clarification_response(clarification_input)
                
                with col_b:
                    if st.button("⏭️ Skip Clarification"):
                        st.session_state.current_stage = 'research'
                        st.session_state.awaiting_clarification = False
                        st.rerun()
            else:
                st.info("Processing your clarification...")
        
        # Research stage - run the supervisor workflow
        elif st.session_state.current_stage == 'research':
            # Auto-run research when entering this stage
            if not st.session_state.processing_research and 'research_completed' not in st.session_state:
                st.session_state.processing_research = True
                
                st.info("🔄 Research in progress... Please wait.")
                
                with st.spinner("Conducting comprehensive research..."):
                    # Prepare state for supervisor with the research brief
                    supervisor_state = {
                        "supervisor_messages": st.session_state.get("supervisor_messages", []),
                        "research_brief": st.session_state.get("research_brief", ""),
                        "notes": [],
                        "research_iterations": 0,
                        "raw_notes": []
                    }
                    
                    # Run the supervisor workflow
                    result = run_async_supervisor(supervisor_state)
                    
                    if result:
                        st.session_state.research_results = result
                        st.session_state.research_completed = True
                        st.session_state.current_stage = 'final_report'
                        
                        # Extract different types of messages for display
                        if 'supervisor_messages' in result:
                            st.session_state.supervisor_messages = result['supervisor_messages']
                        
                        st.success("Research completed successfully! Proceeding to final report generation...")
                        st.rerun()
                    else:
                        st.error("Research workflow failed to complete.")
                        st.session_state.current_stage = 'initial'
                        # Clean up research state
                        for key in ['processing_research', 'research_completed']:
                            if key in st.session_state:
                                del st.session_state[key]
                        st.rerun()
            
            elif st.session_state.get('research_completed', False):
                st.success("✅ Research completed! Proceeding to final report generation...")
                st.info("The system will automatically generate the final report...")
        
        # Final report generation stage
        elif st.session_state.current_stage == 'final_report':
            # Auto-run final report generation when entering this stage
            if not st.session_state.processing_final_report and 'final_report_completed' not in st.session_state:
                st.session_state.processing_final_report = True
                
                st.info("📝 Generating final report... Please wait.")
                
                with st.spinner("Synthesizing research findings into final report..."):
                    # Prepare state for final report generation
                    final_report_state = {
                        "research_brief": st.session_state.get("research_brief", ""),
                        "notes": st.session_state.research_results.get("notes", []),
                        "raw_notes": st.session_state.research_results.get("raw_notes", [])
                    }
                    
                    # Generate the final report
                    report_result = run_async_final_report(final_report_state)
                    
                    if report_result and 'final_report' in report_result:
                        st.session_state.final_report = report_result['final_report']
                        st.session_state.final_report_completed = True
                        st.session_state.current_stage = 'complete'
                        
                        st.success("Final report generated successfully!")
                        st.rerun()
                    else:
                        st.error("Final report generation failed.")
                        st.session_state.current_stage = 'research'
                        # Clean up final report state
                        for key in ['processing_final_report', 'final_report_completed']:
                            if key in st.session_state:
                                del st.session_state[key]
                        st.rerun()
            
            elif st.session_state.get('final_report_completed', False):
                st.success("✅ Final report generated! View results below.")
        
        elif st.session_state.current_stage == 'complete':
            st.success("✅ Research and Final Report Completed!")
            
            # Display the final report prominently
            if st.session_state.final_report:
                st.subheader("📊 Final Research Report")
                st.markdown(st.session_state.final_report)
            
            # Display other key results in expandable sections
            if st.session_state.research_results:
                results = st.session_state.research_results
                
                # Show research brief if available
                if 'research_brief' in results and results['research_brief']:
                    with st.expander("📋 Research Brief", expanded=False):
                        st.info(results['research_brief'])
                
                # Show notes if available
                if 'notes' in results and results['notes']:
                    with st.expander(f"📝 Research Notes ({len(results['notes'])} notes)", expanded=False):
                        for i, note in enumerate(results['notes'], 1):
                            st.markdown(f"**Note {i}:**")
                            st.markdown(note)
                            st.markdown("---")
            
            # Download options - FIXED VERSION
            st.subheader("💾 Export Options")
            if st.session_state.final_report:
                # Create downloadable content with proper string formatting
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                research_brief = st.session_state.get('research_brief', 'N/A')
                final_report = st.session_state.final_report
                
                # Build the report content safely
                report_content = "# Research Report\n"
                report_content += f"Generated on: {timestamp}\n\n"
                report_content += "## Research Brief\n"
                report_content += f"{research_brief}\n\n"
                report_content += "## Final Report\n"
                report_content += f"{final_report}\n"
                
                st.download_button(
                    label="📥 Download Final Report (Markdown)",
                    data=report_content,
                    file_name=f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown"
                )
            
            if st.button("🔄 Start New Research"):
                # Reset for new research
                keys_to_reset = ['processing_research', 'research_completed', 'research_results', 
                               'research_brief', 'clarification_question', 'final_report',
                               'processing_final_report', 'final_report_completed']
                for key in keys_to_reset:
                    if key in st.session_state:
                        del st.session_state[key]
                st.session_state.current_stage = 'initial'
                st.session_state.conversation_history = []
                st.rerun()
    
    with col2:
        st.header("System Messages & Debug Info")
        
        # Display different message types
        tabs = st.tabs(["Final Report", "Conversation", "Supervisor", "System Info", "Raw Data"])
        
        with tabs[0]:
            st.subheader("📊 Final Report")
            if st.session_state.final_report:
                st.markdown("**Generated Final Report:**")
                st.markdown(st.session_state.final_report)
            else:
                st.info("Final report will appear here after research completion.")
        
        with tabs[1]:
            st.subheader("🗨️ Main Conversation")
            if st.session_state.conversation_history:
                display_message_history(
                    st.session_state.conversation_history,
                    "Conversation Messages",
                    "conv"
                )
            else:
                st.info("No conversation messages yet.")
        
        with tabs[2]:
            st.subheader("👥 Supervisor Messages")
            if st.session_state.supervisor_messages:
                display_message_history(
                    st.session_state.supervisor_messages,
                    "Supervisor Messages",
                    "super"
                )
            else:
                st.info("No supervisor messages yet.")
        
        with tabs[3]:
            st.subheader("⚙️ System Information")
            if st.session_state.research_results or st.session_state.final_report:
                results = st.session_state.research_results or {}
                
                # Show metadata
                metadata = {
                    "Research Iterations": results.get('research_iterations', 0),
                    "Number of Notes": len(results.get('notes', [])),
                    "Number of Raw Notes": len(results.get('raw_notes', [])),
                    "Has Research Brief": bool(st.session_state.research_brief),
                    "Has Final Report": bool(st.session_state.final_report),
                    "Final Report Length": len(st.session_state.final_report) if st.session_state.final_report else 0,
                    "Current Stage": st.session_state.current_stage
                }
                
                st.json(metadata)
                
                # Show research brief separately if available
                if st.session_state.research_brief:
                    st.subheader("Research Brief")
                    st.text_area("Generated Research Brief:", 
                               value=st.session_state.research_brief, 
                               height=150, 
                               disabled=True)
            else:
                st.info("No system information available yet.")
        
        with tabs[4]:
            st.subheader("🔍 Raw Research Data")
            if st.session_state.research_results:
                # Show the complete state in an expandable JSON view
                with st.expander("Complete State Data", expanded=False):
                    try:
                        # Convert messages to string representations for JSON serialization
                        display_data = {}
                        for key, value in st.session_state.research_results.items():
                            if key in ['messages', 'supervisor_messages']:
                                # Convert messages to readable format
                                display_data[key] = [
                                    {
                                        'type': type(msg).__name__,
                                        'content': format_message_content(msg)
                                    } for msg in value
                                ]
                            else:
                                display_data[key] = value
                        
                        st.json(display_data)
                    except Exception as e:
                        st.error(f"Error displaying raw data: {e}")
                        st.text(str(st.session_state.research_results))
            else:
                st.info("No raw data available yet.")
    
    # Footer
    st.markdown("---")
    st.markdown("**Multi-Agent Research System** - Powered by LangGraph and Streamlit")

if __name__ == "__main__":
    main()