from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError, DatabaseError
import logging
import json
import uuid
from ..database import get_db
from ..core.deps import get_current_user
from ..models.user import User
from ..models.conversation import Conversation
from ..schemas.chat import MessageCreate, ChatResponse
from ..services.chat_service import ChatService
from ..config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

# Initialize chat service
chat_service = ChatService()


@router.post("", response_model=ChatResponse)
async def send_message(
    message_data: MessageCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Send a message and get AI response."""
    try:
        # Verify conversation belongs to user
        conversation = db.query(Conversation).filter(
            Conversation.id == message_data.conversation_id,
            Conversation.user_id == user.id
        ).first()

        if not conversation:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found"
            )

        # Generate response
        result = await chat_service.generate_chat_response(
            db=db,
            user=user,
            content=message_data.content,
            conversation_id=message_data.conversation_id,
            document_id=message_data.document_id,
            model=message_data.model or settings.DEFAULT_CHAT_MODEL,
            use_agent=message_data.use_agent or False,
            provider_hint=message_data.provider
        )

        return ChatResponse(**result)

    except HTTPException:
        raise
    except ValueError as e:
        db.rollback()
        logger.error(f"ValueError in send_message: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request"
        )
    except (SQLAlchemyError, DatabaseError) as e:
        db.rollback()
        logger.error(f"Database error in send_message: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error"
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Unexpected error in send_message: {str(e)}", exc_info=True)
        request_id = str(uuid.uuid4())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process message (ref: {request_id})"
        )


@router.post("/stream")
async def send_message_stream(
    message_data: MessageCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Send a message and get streaming AI response using Server-Sent Events.

    Supports both linear pipeline and agent workflow streaming.
    If use_agent=True, streams intermediate workflow steps (understand, retrieve, generate, verify).
    """
    try:
        # Verify conversation belongs to user
        conversation = db.query(Conversation).filter(
            Conversation.id == message_data.conversation_id,
            Conversation.user_id == user.id
        ).first()

        if not conversation:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found"
            )

        async def generate():
            try:
                # Route to agent streaming if requested
                if message_data.use_agent:
                    async for chunk in chat_service.generate_chat_response_stream_with_agent(
                        db=db,
                        user=user,
                        content=message_data.content,
                        conversation_id=message_data.conversation_id,
                        document_id=message_data.document_id,
                        model=message_data.model or settings.DEFAULT_CHAT_MODEL,
                        provider_hint=message_data.provider
                    ):
                        yield chunk
                else:
                    # Use linear pipeline streaming
                    async for chunk in chat_service.generate_chat_response_stream(
                        db=db,
                        user=user,
                        content=message_data.content,
                        conversation_id=message_data.conversation_id,
                        document_id=message_data.document_id,
                        model=message_data.model or settings.DEFAULT_CHAT_MODEL,
                        provider_hint=message_data.provider
                    ):
                        yield chunk
            except Exception as e:
                logger.error(f"Error in streaming response: {str(e)}", exc_info=True)
                error_data = json.dumps({'type': 'error', 'content': 'Streaming interrupted'})
                yield f"data: {error_data}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"  # Disable buffering for nginx
            }
        )

    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"ValueError in send_message_stream: {str(e)}", exc_info=True)
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request"
        )
    except Exception as e:
        logger.error(f"Unexpected error in send_message_stream: {str(e)}", exc_info=True)
        db.rollback()
        request_id = str(uuid.uuid4())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start streaming (ref: {request_id})"
        )

