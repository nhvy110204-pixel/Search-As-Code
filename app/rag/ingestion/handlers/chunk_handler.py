import uuid
from uuid import UUID
from typing import Dict, Any, List, Sequence
import math
import re
try:
    import blake3
except ImportError:
    import hashlib
    class _Blake3Shim:
        def __init__(self, data: bytes = b""):
            self._h = hashlib.sha256(data)
        def update(self, data: bytes):
            self._h.update(data)
        def hexdigest(self):
            return self._h.hexdigest()
        def digest(self):
            return self._h.digest()
    class _Blake3ModuleShim:
        @staticmethod
        def blake3(data: bytes = b""):
            return _Blake3Shim(data)
    blake3 = _Blake3ModuleShim()
import logging
import numpy as np
from app.observability.metrics import track_step_duration
from app.rag.embeddings.providers.async_openai_provider import AsyncOpenAIEmbeddingProvider

logger = logging.getLogger(__name__)

def _block_text(block: Dict[str, Any]) -> str:
    values: list[str] = []
    for key in ("text", "content", "table_body", "image_caption", "table_caption"):
        value = block.get(key)
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
        elif isinstance(value, list):
            values.extend(str(item).strip() for item in value if str(item).strip())
    return "\n".join(values)


def _block_asset_type(block: Dict[str, Any]) -> str:
    block_type = str(block.get("asset_type") or block.get("type") or "").lower()
    if "table" in block_type:
        return "table"
    if block_type in {"image", "picture", "figure", "diagram", "diagram_image"}:
        return "diagram_image"
    return "text"


def _normalized_crop(block: Dict[str, Any]) -> list[float] | None:
    value = block.get("crop") or block.get("bounding_box")
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        coordinates = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    x0, y0, x1, y1 = coordinates
    if (
        any(not math.isfinite(item) for item in coordinates)
        or not (0 <= x0 < x1 <= 1)
        or not (0 <= y0 < y1 <= 1)
    ):
        return None
    return coordinates


def _image_refs(block: Dict[str, Any]) -> list[str]:
    values = block.get("image_refs") or block.get("image_ref") or block.get("asset_id")
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return []
    return [
        value for value in values
        if isinstance(value, str) and value and not value.startswith(("/", "\\"))
        and ".." not in value.split("/")
        and ".." not in value.split("\\")
    ]


def _page_metadata(
    content: str,
    blocks: Sequence[Dict[str, Any]],
    parser_metadata: Dict[str, Any],
    page_index: int | None = None,
) -> Dict[str, Any]:
    normalized_content = " ".join(re.findall(r"\w+", content.casefold()))
    matched_blocks: list[Dict[str, Any]] = []
    for block in blocks:
        block_page = block.get("page_index", block.get("page_idx"))
        if page_index is not None and block_page != page_index:
            continue
        block_text = _block_text(block)
        normalized_block = " ".join(re.findall(r"\w+", block_text.casefold()))
        if not normalized_block or not normalized_content:
            continue
        if normalized_block in normalized_content or normalized_content in normalized_block:
            matched_blocks.append(block)
    if page_index is not None and type(page_index) is int and page_index >= 0:
        page_indexes = {page_index}
    else:
        exact_block_pages = set()
        for block in blocks:
            normalized_block = " ".join(
                re.findall(r"\w+", _block_text(block).casefold())
            )
            block_page = block.get("page_index", block.get("page_idx"))
            if (
                normalized_block
                and normalized_block == normalized_content
                and type(block_page) is int
                and block_page >= 0
            ):
                exact_block_pages.add(block_page)
        page_indexes = {
            next(iter(exact_block_pages))
        } if len(exact_block_pages) == 1 else set()
    metadata: Dict[str, Any] = {
        "page_locator_status": "located" if len(page_indexes) == 1 else "unlocated",
        "source_digest": parser_metadata.get("source_hash"),
        "parser_signature": parser_metadata.get("parser_signature"),
        "source_schema_version": parser_metadata.get("source_schema_version", 1),
    }
    if len(page_indexes) == 1:
        page_index = next(iter(page_indexes))
        metadata["page_index"] = page_index
        metadata["page_number"] = page_index + 1

    asset_types = {_block_asset_type(block) for block in matched_blocks}
    if "table" in asset_types:
        metadata["asset_type"] = "table"
    elif "diagram_image" in asset_types:
        metadata["asset_type"] = "diagram_image"
    elif len(asset_types) == 1:
        metadata["asset_type"] = next(iter(asset_types))
    else:
        metadata["asset_type"] = "text"

    crop_blocks = matched_blocks
    if "table" in asset_types:
        crop_blocks = [
            block for block in matched_blocks
            if _block_asset_type(block) == "table"
        ]
    elif "diagram_image" in asset_types:
        crop_blocks = [
            block for block in matched_blocks
            if _block_asset_type(block) == "diagram_image"
        ]
    # A chunk usually spans several blocks on one page; keeping the crop only
    # for single-block chunks drops it for most chunks. Union the block crops
    # when they all live on the chunk's page so preview can clip the region.
    crop_pairs = [
        (_normalized_crop(block), block.get("page_index", block.get("page_idx")))
        for block in crop_blocks
    ]
    valid_crops = [(crop, page) for crop, page in crop_pairs if crop is not None]
    if valid_crops:
        crop_pages = {page for _, page in valid_crops}
        located_page = metadata.get("page_index")
        if len(crop_pages) == 1 and (located_page is None or crop_pages == {located_page}):
            metadata["crop"] = [
                min(crop[0] for crop, _ in valid_crops),
                min(crop[1] for crop, _ in valid_crops),
                max(crop[2] for crop, _ in valid_crops),
                max(crop[3] for crop, _ in valid_crops),
            ]

    refs = []
    for block in matched_blocks:
        refs.extend(_image_refs(block))
    metadata["image_refs"] = list(dict.fromkeys(refs))
    return metadata


def _validated_page_texts(
    raw_pages: Any,
    markdown: str,
) -> list[dict[str, Any]] | None:
    if not isinstance(raw_pages, list) or not raw_pages:
        return None

    pages: list[dict[str, Any]] = []
    for expected_index, page in enumerate(raw_pages):
        if (
            not isinstance(page, dict)
            or type(page.get("page_index")) is not int
            or page["page_index"] != expected_index
        ):
            return None

        page_text = page.get("text")
        start = page.get("start")
        end = page.get("end")
        if type(start) is int or type(end) is int:
            if (
                type(start) is not int
                or type(end) is not int
                or start < 0
                or end < start
                or end > len(markdown)
            ):
                return None
            ranged_text = markdown[start:end]
            if isinstance(page_text, str) and page_text != ranged_text:
                return None
            page_text = ranged_text
        elif not isinstance(page_text, str):
            return None

        pages.append({"page_index": expected_index, "text": page_text})

    if "\n\n".join(page["text"] for page in pages) != markdown:
        return None
    return pages


class SemanticChunker:
    def __init__(
        self,
        max_chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
        similarity_percentile: float = 25.0,
        batch_size: int = 100
    ):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.similarity_percentile = similarity_percentile
        self.batch_size = batch_size
        self.embedding_provider = AsyncOpenAIEmbeddingProvider()
    
    async def chunk(self, markdown: str) -> List[Dict[str, Any]]:
        if not markdown:
            return []

        sentences = self._split_into_sentences(markdown)
        
        if not sentences:
            return []
        
        embeddings = await self._get_embeddings_batch(sentences)
        
        dynamic_threshold = self._calculate_dynamic_threshold(embeddings)
        logger.info(f"Dynamic similarity threshold: {dynamic_threshold:.4f} (percentile: {self.similarity_percentile})")
        
        chunks = self._group_by_similarity(sentences, embeddings, dynamic_threshold)
        
        chunks = self._apply_size_constraints(chunks)
        
        return chunks

    async def chunk_pages(
        self, pages: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        page_chunks: List[Dict[str, Any]] = []
        for page in pages:
            page_index = page.get("page_index")
            page_text = page.get("text")
            if type(page_index) is not int or page_index < 0:
                continue
            if not isinstance(page_text, str) or not page_text.strip():
                continue
            for chunk in await self.chunk(page_text):
                page_chunks.append({**chunk, "page_index": page_index})
        return page_chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:

        paragraphs = re.split(r"\n\n+", text.strip())
        sentences = []
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            sentence_splits = re.split(r'(?<=[.!?])\s+', para)
            for sent in sentence_splits:
                sent = sent.strip()
                if sent:
                    sentences.append(sent)
        
        return sentences
    
    async def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        all_embeddings = []
        
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            embeddings = await self.embedding_provider.embed_texts(batch)
            all_embeddings.extend(embeddings)
        
        return all_embeddings
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        
        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _calculate_dynamic_threshold(self, embeddings: List[List[float]]) -> float:
        if len(embeddings) < 2:
            return 0.75
        
        consecutive_similarities = []
        for i in range(len(embeddings) - 1):
            similarity = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            consecutive_similarities.append(similarity)
        
        if not consecutive_similarities:
            return 0.75
        
        threshold = np.percentile(consecutive_similarities, self.similarity_percentile)
        
        threshold = max(0.1, min(0.9, threshold))
        
        return threshold
    
    def _group_by_similarity(self, sentences: List[str], embeddings: List[List[float]], threshold: float) -> List[Dict[str, Any]]:
        if not sentences:
            return []
        
        chunks = []
        current_chunk_sentences = [sentences[0]]
        current_chunk_text = sentences[0]
        
        for i in range(1, len(sentences)):
            current_sentence = sentences[i]
            current_embedding = embeddings[i]
            prev_embedding = embeddings[i - 1]
            
            similarity = self._cosine_similarity(current_embedding, prev_embedding)
            
            potential_size = len(current_chunk_text) + len(current_sentence) + 2 
            if (similarity < threshold and 
                len(current_chunk_text) >= self.min_chunk_size) or \
               (potential_size > self.max_chunk_size and 
                len(current_chunk_text) >= self.min_chunk_size):
                
                chunks.append({
                    "content": current_chunk_text.strip(),
                    "header": "",
                })
                
                current_chunk_sentences = [current_sentence]
                current_chunk_text = current_sentence
            else:
                current_chunk_sentences.append(current_sentence)
                current_chunk_text += " " + current_sentence
        
        if current_chunk_text.strip():
            chunks.append({
                "content": current_chunk_text.strip(),
                "header": "",
            })
        
        return chunks
    
    def _apply_size_constraints(self, chunks: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if not chunks:
            return []

        if len(chunks) <= 1:
            return chunks
        
        overlapped = []
        for i, chunk in enumerate(chunks):
            content = chunk["content"]
            
            if i > 0 and self.chunk_overlap > 0: 
                prev_content = chunks[i - 1]["content"]
                words = prev_content.split()
                overlap_words = words[-self.chunk_overlap:] if len(words) > self.chunk_overlap else words
                overlap_text = " ".join(overlap_words)
                content = overlap_text + " " + content
            
            overlapped.append({
                "content": content,
                "header": chunk["header"],
            })
        
        return overlapped


@track_step_duration("chunk")
async def chunk_handler(
    uow,
    document_id: UUID,
    project_id: UUID,
    pipeline_state
) -> Dict[str, Any]:

    document = uow.documents.get(document_id)
    
    if not document:
        raise ValueError(f"Document {document_id} not found")
    
    if not document.markdown_content:
        raise ValueError(f"Document {document_id} has no markdown content")
    
    chunker = SemanticChunker(
        max_chunk_size=1000,
        chunk_overlap=200,
        min_chunk_size=100,
        similarity_percentile=25.0,
        batch_size=100
    )
    
    parser_metadata = document.processing_metadata.get("parser", {})
    if not isinstance(parser_metadata, dict):
        parser_metadata = {}
    else:
        parser_metadata = dict(parser_metadata)
    if not parser_metadata.get("source_digest") and document.blake3_hash:
        parser_metadata["source_digest"] = document.blake3_hash
    raw_blocks = pipeline_state.parse.metadata.get("blocks", [])
    page_blocks = [
        block for block in raw_blocks
        if isinstance(block, dict)
    ] if isinstance(raw_blocks, list) else []
    pages = _validated_page_texts(
        pipeline_state.parse.metadata.get("pages"),
        document.markdown_content,
    )
    page_aware = pages is not None
    if page_aware and any(page["text"].strip() for page in pages):
        raw_chunks = await chunker.chunk_pages(pages)
    else:
        raw_chunks = await chunker.chunk(document.markdown_content)
    
    if not raw_chunks:
        logger.warning(f"No chunks generated for document {document_id}")
        return {"chunk_count": 0, "chunk_hashes": []}
    
    chunk_data_list = []
    chunk_hashes = []
    pages_by_chunk_hash: dict[str, set[int | None]] = {}
    for raw_chunk in raw_chunks:
        content = raw_chunk["content"]
        hasher = blake3.blake3()
        hasher.update(content.encode("utf-8"))
        raw_page_index = raw_chunk.get("page_index")
        page_index = raw_page_index if type(raw_page_index) is int else None
        pages_by_chunk_hash.setdefault(hasher.hexdigest(), set()).add(page_index)
    
    for idx, raw_chunk in enumerate(raw_chunks):
        content = raw_chunk["content"]
        raw_page_index = raw_chunk.get("page_index") if page_aware else None
        page_metadata = _page_metadata(
            content,
            page_blocks,
            parser_metadata,
            page_index=raw_page_index if type(raw_page_index) is int else None,
        )

        hasher = blake3.blake3()
        hasher.update(content.encode('utf-8'))
        chunk_hash = hasher.hexdigest()
        if len(pages_by_chunk_hash[chunk_hash]) > 1:
            page_metadata["page_locator_status"] = "unlocated"
            page_metadata.pop("page_index", None)
            page_metadata.pop("page_number", None)
            page_metadata.pop("crop", None)
        
        # 4-tier Chunk Fingerprint: guarantees deterministic uniqueness per document slot
        fingerprint_hasher = blake3.blake3()
        fingerprint_hasher.update(f"{document_id}:{idx}:{chunk_hash}".encode('utf-8'))
        chunk_fingerprint = fingerprint_hasher.hexdigest()
        
        chunk_hashes.append(chunk_hash)
        embedding_id = uuid.uuid4()
        token_count = max(1, len(content.split()))

        chunk_data = {
            "document_id": str(document_id),
            "chunk_index": idx,
            "content": content,
            "chunk_hash": chunk_hash,
            "embedding_id": str(embedding_id),
            "token_count": token_count,
            "page_index": page_metadata.get("page_index"),
            "page_number": page_metadata.get("page_number"),
            "crop": page_metadata.get("crop"),
            "asset_type": page_metadata["asset_type"],
            "image_refs": page_metadata["image_refs"],
            "source_digest": page_metadata.get("source_digest"),
            "parser_signature": page_metadata.get("parser_signature"),
            "source_schema_version": page_metadata["source_schema_version"],
            "embed_status": "pending",
            "chunk_source": "auto",
            "meta_data": {
                "chunk_fingerprint": chunk_fingerprint,
                **page_metadata,
            },
        }
        
        chunk_data_list.append(chunk_data)
    
    pipeline_state.chunk_hashes = chunk_hashes
    # Một tài liệu chỉ sở hữu một chunk row cho mỗi chunk_hash, nên số chunk
    # mong đợi của Reconciliation Gate phải bằng số hash duy nhất.
    unique_chunk_count = len(dict.fromkeys(chunk_hashes))
    pipeline_state.expected_chunk_count = unique_chunk_count
    pipeline_state.chunk.metadata["chunk_data_list"] = chunk_data_list

    logger.info(
        f"Generated {len(chunk_data_list)} chunks for document {document_id} "
        f"(expected_chunk_count={pipeline_state.expected_chunk_count})"
    )

    return {
        "chunk_count": unique_chunk_count,
        "expected_chunk_count": unique_chunk_count,
        "chunk_hashes": chunk_hashes,
        "chunk_data_list": chunk_data_list,
    }
