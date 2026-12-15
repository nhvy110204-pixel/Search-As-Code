import logging
from typing import Optional
from uuid import UUID

from app.models.user_preference import UserPreference
from app.repositories.memory_event import MemoryEventRepository
from app.repositories.user_preference import UserPreferenceRepository
from app.schemas.dto.settings import SettingsResponse, SettingsUpdate
from app.services.agent.memory_stamps import sanitize_stamp_label
from app.services.core.base import BaseService
from app.config.settings import settings
from app.shared.enums import MemorySurface

logger = logging.getLogger(__name__)


class SettingsService(BaseService[UserPreference, dict, SettingsUpdate]):
    def __init__(self, repository: UserPreferenceRepository):
        super().__init__(repository)

    def get_user_settings(self, user_id: str) -> SettingsResponse:
        """Get settings for a user, return default if not exists"""
        pref = self.repo.get_or_create_by_user_id(user_id)
        preferences = pref.preferences.copy()
        
        # Populate provider availability based on environment variables
        providers = preferences.get("providers") or {}
        
        # OpenAI
        openai_pref = providers.get("openai") or {}
        if not openai_pref.get("has_api_key"):
            openai_pref["has_api_key"] = bool(settings.OPENAI_API_KEY)
            openai_pref["configured"] = openai_pref.get("configured", False)
        providers["openai"] = openai_pref
        
        preferences["providers"] = providers
        return SettingsResponse.model_validate(preferences)

    def update_user_settings(self, user_id: str, settings_update: SettingsUpdate) -> SettingsResponse:
        """Update settings for a user"""
        pref = self.repo.get_or_create_by_user_id(user_id)
        current_preferences = pref.preferences.copy()
        
        # Merge update data
        update_data = settings_update.model_dump(exclude_unset=True)
        current_preferences.update(update_data)
        
        # Update the preference
        self.repo.update(pref, {"preferences": current_preferences})

        # L1 stamp (global, project_id NULL): changed keys only, never values.
        # Savepoint-isolated + warning-only: a stamp failure must not fail
        # the settings write.
        changed_label = sanitize_stamp_label(
            "updated preferences: " + ", ".join(sorted(update_data.keys()))
            if update_data
            else "updated preferences"
        )
        try:
            with self.repo.db.begin_nested():
                MemoryEventRepository(self.repo.db).create_stamp(
                    UUID(str(user_id)),
                    MemorySurface.PREFERENCE,
                    changed_label,
                    project_id=None,
                )
        except Exception:
            logger.warning("Failed to record L1 preference stamp", exc_info=True)

        return SettingsResponse.model_validate(current_preferences)
