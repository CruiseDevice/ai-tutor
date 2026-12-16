from fastapi import APIRouter, Depends

from ..core.deps import get_current_user
from ..models.user import User
from ..services.model_catalog import get_model_catalog_service

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
async def list_models(user: User = Depends(get_current_user)):
    """List the chat models the user's saved provider keys can access."""
    return await get_model_catalog_service().list_models_for_user(user)
