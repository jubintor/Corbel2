"""Progressive-disclosure Skill Registry and governed frontend/API skill storage for Corbel."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from typing import Any

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    tenant_id: str
    owner_user_id: str
    name: str
    description: str
    instructions: str
    allowed_tools: tuple[str, ...] = ()
    visibility: str = "personal"  # "personal" | "tenant"
    status: str = "active"  # "active" | "pending_review"
    sha256: str = ""


def looks_like_skill_markdown(raw_text: str) -> bool:
    """Detect whether an uploaded markdown file is a SKILL.md playbook rather than a RAG document."""
    stripped = raw_text.lstrip()
    if not stripped.startswith("---"):
        return False
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        return False
    frontmatter = parts[1].lower()
    return ("name:" in frontmatter) and ("description:" in frontmatter)


def parse_skill_markdown(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse minimal YAML frontmatter + Markdown playbook body."""
    stripped = raw_text.lstrip()
    if not stripped.startswith("---"):
        raise ValueError("SKILL.md must start with YAML frontmatter ('---').")
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        raise ValueError("SKILL.md frontmatter is missing closing '---'.")
    fm_block, body = parts[1], parts[2].strip()
    meta: dict[str, Any] = {}
    for line in fm_block.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        key = k.strip().lower()
        val = v.strip().strip('"').strip("'")
        if key == "allowed_tools":
            cleaned = val.strip("[]")
            meta[key] = [item.strip().strip('"').strip("'") for item in cleaned.split(",") if item.strip()]
        else:
            meta[key] = val
    return meta, body


def extract_skill_from_zip(zip_bytes: bytes, *, max_uncompressed_bytes: int = 256 * 1024) -> str:
    """Safely extract SKILL.md from an uploaded zip archive, blocking traversal/symlinks."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        total = 0
        skill_md_content: str | None = None
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/"):
                raise ValueError(f"Unsafe path in skill archive: {info.filename!r}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Symlinks are forbidden in skill archives: {info.filename!r}")
            total += info.file_size
            if total > max_uncompressed_bytes:
                raise ValueError("Skill archive exceeds maximum uncompressed size limit.")
            if not info.is_dir() and (norm == "SKILL.md" or norm.endswith("/SKILL.md")) and norm.count("/") <= 1:
                skill_md_content = zf.read(info.filename).decode("utf-8")
        if not skill_md_content:
            raise ValueError("Skill archive must contain a top-level SKILL.md file.")
        return skill_md_content


class TenantSkillRegistry:
    """Multi-tenant skill registry with progressive disclosure."""

    def __init__(self) -> None:
        self._skills: dict[tuple[str, str], SkillSpec] = {}

    def register_skill(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        name: str,
        description: str,
        instructions: str,
        allowed_tools: list[str] | tuple[str, ...] = (),
        visibility: str = "personal",
        require_review: bool = False,
    ) -> SkillSpec:
        clean_name = name.strip().lower()
        if not _SKILL_NAME_RE.match(clean_name):
            raise ValueError(
                f"Invalid skill name '{name}': must match ^[a-z0-9][a-z0-9-]{{1,62}}$."
            )
        if not description.strip() or not instructions.strip():
            raise ValueError("Skill description and instructions must be non-empty.")
        if visibility not in {"personal", "tenant"}:
            raise ValueError("Skill visibility must be 'personal' or 'tenant'.")

        digest = hashlib.sha256(f"{clean_name}:{description}:{instructions}".encode("utf-8")).hexdigest()
        spec = SkillSpec(
            skill_id=f"skill-{digest[:12]}",
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            name=clean_name,
            description=description.strip(),
            instructions=instructions.strip(),
            allowed_tools=tuple(dict.fromkeys(t.strip() for t in allowed_tools if t.strip())),
            visibility=visibility,
            status="pending_review" if require_review else "active",
            sha256=digest,
        )
        self._skills[(tenant_id, clean_name)] = spec
        return spec

    def list_visible(self, tenant_id: str, user_id: str) -> list[SkillSpec]:
        out: list[SkillSpec] = []
        for (tid, _), spec in sorted(self._skills.items()):
            if tid != tenant_id or spec.status != "active":
                continue
            if spec.visibility == "tenant" or spec.owner_user_id == user_id:
                out.append(spec)
        return out

    def get_skill(self, tenant_id: str, user_id: str, name: str) -> SkillSpec | None:
        spec = self._skills.get((tenant_id, name.strip().lower()))
        if spec is None or spec.status != "active":
            return None
        if spec.visibility == "tenant" or spec.owner_user_id == user_id:
            return spec
        return None

    def build_progressive_prompt_addon(
        self,
        *,
        tenant_id: str,
        user_id: str,
        pinned_skill: str | None = None,
    ) -> tuple[str, SkillSpec | None]:
        """Return compact catalog index + full instructions ONLY for an explicitly pinned/active skill."""
        visible = self.list_visible(tenant_id, user_id)
        if not visible and not pinned_skill:
            return "", None

        lines = ["Available Tenant Skills (progressive disclosure — request/pin by name):"]
        for s in visible:
            lines.append(f"- {s.name}: {s.description}")

        active: SkillSpec | None = None
        if pinned_skill:
            active = self.get_skill(tenant_id, user_id, pinned_skill)
            if active is None:
                raise PermissionError(
                    f"Skill '{pinned_skill}' is not available or not authorized for this user/tenant."
                )
            lines.append(f"\n[ACTIVE SKILL: {active.name}]\n{active.instructions}")
        return "\n".join(lines), active

    async def setup(self) -> None:
        """No-op for in-memory registry; overridden by PostgreSQL-backed registry."""
        return None

    async def aregister_skill(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        name: str,
        description: str,
        instructions: str,
        allowed_tools: list[str] | tuple[str, ...] = (),
        visibility: str = "personal",
        require_review: bool = False,
    ) -> SkillSpec:
        return self.register_skill(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            name=name,
            description=description,
            instructions=instructions,
            allowed_tools=allowed_tools,
            visibility=visibility,
            require_review=require_review,
        )

    async def alist_visible(self, tenant_id: str, user_id: str) -> list[SkillSpec]:
        return self.list_visible(tenant_id, user_id)

    async def aget_skill(self, tenant_id: str, user_id: str, name: str) -> SkillSpec | None:
        return self.get_skill(tenant_id, user_id, name)

    async def abuild_progressive_prompt_addon(
        self,
        *,
        tenant_id: str,
        user_id: str,
        pinned_skill: str | None = None,
    ) -> tuple[str, SkillSpec | None]:
        return self.build_progressive_prompt_addon(
            tenant_id=tenant_id,
            user_id=user_id,
            pinned_skill=pinned_skill,
        )


_PG_SKILLS_DDL = """
CREATE TABLE IF NOT EXISTS corbel_skills (
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    description TEXT NOT NULL,
    instructions TEXT NOT NULL,
    allowed_tools JSONB NOT NULL DEFAULT '[]'::jsonb,
    visibility TEXT NOT NULL,
    status TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, name)
);
"""


class PostgresSkillRegistry(TenantSkillRegistry):
    """PostgreSQL-backed multi-tenant Skill Registry sharing the psycopg async connection pool."""

    def __init__(self, pool: Any) -> None:
        super().__init__()
        self._pool = pool

    async def setup(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(_PG_SKILLS_DDL)

    @staticmethod
    def _row_to_spec(row: tuple[Any, ...]) -> SkillSpec:
        (
            tenant_id,
            name,
            skill_id,
            owner_user_id,
            description,
            instructions,
            allowed_tools,
            visibility,
            status,
            sha256,
        ) = row
        if isinstance(allowed_tools, str):
            allowed_tools = json.loads(allowed_tools)
        return SkillSpec(
            skill_id=str(skill_id),
            tenant_id=str(tenant_id),
            owner_user_id=str(owner_user_id),
            name=str(name),
            description=str(description),
            instructions=str(instructions),
            allowed_tools=tuple(str(t) for t in (allowed_tools or ())),
            visibility=str(visibility),
            status=str(status),
            sha256=str(sha256),
        )

    async def aregister_skill(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        name: str,
        description: str,
        instructions: str,
        allowed_tools: list[str] | tuple[str, ...] = (),
        visibility: str = "personal",
        require_review: bool = False,
    ) -> SkillSpec:
        spec = self.register_skill(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            name=name,
            description=description,
            instructions=instructions,
            allowed_tools=allowed_tools,
            visibility=visibility,
            require_review=require_review,
        )
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO corbel_skills (
                    tenant_id, name, skill_id, owner_user_id, description,
                    instructions, allowed_tools, visibility, status, sha256, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, NOW())
                ON CONFLICT (tenant_id, name) DO UPDATE SET
                    skill_id = EXCLUDED.skill_id,
                    owner_user_id = EXCLUDED.owner_user_id,
                    description = EXCLUDED.description,
                    instructions = EXCLUDED.instructions,
                    allowed_tools = EXCLUDED.allowed_tools,
                    visibility = EXCLUDED.visibility,
                    status = EXCLUDED.status,
                    sha256 = EXCLUDED.sha256,
                    updated_at = NOW()
                """,
                (
                    spec.tenant_id,
                    spec.name,
                    spec.skill_id,
                    spec.owner_user_id,
                    spec.description,
                    spec.instructions,
                    json.dumps(list(spec.allowed_tools)),
                    spec.visibility,
                    spec.status,
                    spec.sha256,
                ),
            )
        return spec

    async def alist_visible(self, tenant_id: str, user_id: str) -> list[SkillSpec]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT tenant_id, name, skill_id, owner_user_id, description,
                       instructions, allowed_tools, visibility, status, sha256
                FROM corbel_skills
                WHERE tenant_id = %s
                  AND status = 'active'
                  AND (visibility = 'tenant' OR owner_user_id = %s)
                ORDER BY name ASC
                """,
                (tenant_id, user_id),
            )
            rows = await cur.fetchall()
        return [self._row_to_spec(r) for r in rows]

    async def aget_skill(self, tenant_id: str, user_id: str, name: str) -> SkillSpec | None:
        clean_name = name.strip().lower()
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT tenant_id, name, skill_id, owner_user_id, description,
                       instructions, allowed_tools, visibility, status, sha256
                FROM corbel_skills
                WHERE tenant_id = %s
                  AND name = %s
                  AND status = 'active'
                  AND (visibility = 'tenant' OR owner_user_id = %s)
                """,
                (tenant_id, clean_name, user_id),
            )
            row = await cur.fetchone()
        return self._row_to_spec(row) if row is not None else None

    async def abuild_progressive_prompt_addon(
        self,
        *,
        tenant_id: str,
        user_id: str,
        pinned_skill: str | None = None,
    ) -> tuple[str, SkillSpec | None]:
        visible = await self.alist_visible(tenant_id, user_id)
        if not visible and not pinned_skill:
            return "", None

        lines = ["Available Tenant Skills (progressive disclosure — request/pin by name):"]
        for s in visible:
            lines.append(f"- {s.name}: {s.description}")

        active: SkillSpec | None = None
        if pinned_skill:
            active = await self.aget_skill(tenant_id, user_id, pinned_skill)
            if active is None:
                raise PermissionError(
                    f"Skill '{pinned_skill}' is not available or not authorized for this user/tenant."
                )
            lines.append(f"\n[ACTIVE SKILL: {active.name}]\n{active.instructions}")
        return "\n".join(lines), active
