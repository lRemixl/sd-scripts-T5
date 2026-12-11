from __future__ import annotations
"""Caption rendering shared by datasets and model-free preview tools."""
import hashlib
import json
import math
import os
import random
import re
import unicodedata
import logging
from itertools import combinations
from functools import lru_cache
from string import Formatter
from typing import Dict, List, Optional, Sequence, Tuple, Union
logger = logging.getLogger(__name__)
ANATOMY_UMBRELLA_TAGS = ('worst quality', 'low quality')

DEFAULT_ANATOMY_SPECIFIC_TAGS = ('bad hands', 'bad feet', 'extra arms', 'extra legs', 'extra hands', 'extra feet', 'extra fingers', 'missing arms', 'missing legs', 'missing hands', 'missing feet', 'missing fingers', 'fused fingers', 'malformed hands', 'malformed feet')

NATURAL_LANGUAGE_CAPTION_MD_FORMATS = ('_min_individual_md', '_character_thoughts', '_comic_md', '_long_thoughts')

NATURAL_LANGUAGE_CAPTION_JSON_FORMATS = ('_min_individual_json', '_json_names', '_json_no_names')

NATURAL_LANGUAGE_CAPTION_TEXT_FORMATS = ('_short', '_long_names', '_long_no_names')

NATURAL_LANGUAGE_CAPTION_FORMATS = NATURAL_LANGUAGE_CAPTION_MD_FORMATS + NATURAL_LANGUAGE_CAPTION_JSON_FORMATS + NATURAL_LANGUAGE_CAPTION_TEXT_FORMATS

MERGED_CAPTION_SUFFIX = '_merged_captions.txt'

MERGED_CAPTION_BEGIN = '<<<BOORU_ESSENCE_MERGED_CAPTIONS_V1>>>'

MERGED_CAPTION_V2_BEGIN = '<<<BOORU_ESSENCE_MERGED_CAPTIONS_V2>>>'

MERGED_CAPTION_END = '<<<BOORU_ESSENCE_MERGED_CAPTIONS_END>>>'

MERGED_CAPTION_SECTION_BEGIN_RE = re.compile('^<<<BOORU_ESSENCE_SECTION_BEGIN:([^>]+)>>>$')

MERGED_CAPTION_SECTION_END_RE = re.compile('^<<<BOORU_ESSENCE_SECTION_END:([^>]+)>>>$')

NLP_MERGED_CAPTION_BEGIN = '<<<ANIME_MULTI_CAPTIONS_V5>>>'

NLP_MERGED_CAPTION_END = '<<<ANIME_MULTI_CAPTIONS_V5_END>>>'

NLP_MERGED_CAPTION_SECTION_BEGIN_RE = re.compile('^<<<ANIME_MULTI_CAPTIONS_V5_SECTION_BEGIN:([^>]+)>>>$')

NLP_MERGED_CAPTION_SECTION_END_RE = re.compile('^<<<ANIME_MULTI_CAPTIONS_V5_SECTION_END:([^>]+)>>>$')

NLP_MERGED_CAPTION_MODES = tuple((fmt[1:] for fmt in NATURAL_LANGUAGE_CAPTION_FORMATS)) + ('few_words', 'vibes', 'chars')

NLP_MERGED_CAPTION_ONE_FIELD_MODES = {fmt[1:] + '_one_field': fmt[1:] for fmt in NATURAL_LANGUAGE_CAPTION_JSON_FORMATS + NATURAL_LANGUAGE_CAPTION_MD_FORMATS}

NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES = {mode + '_select_n_fields': mode for mode in ('min_individual_json', 'min_individual_md', 'character_thoughts', 'long_thoughts')}

MERGED_CAPTION_DEFAULT_MODE_WEIGHTS = 'tags=0.60,midjourney_caption=0.25,brief_summary=0.15'

MERGED_CAPTION_DEFAULT_SECTION_DROPOUT = ''

MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE = 'scene_json_one_field'

MERGED_CAPTION_SCENE_JSON_EXCLUDED_FIELDS = frozenset(('characters', 'species', 'subject_count', 'nsfw_level'))

def is_natural_language_caption_path(absolute_path: str) -> bool:
    filename = os.path.basename(absolute_path)
    name_no_ext = os.path.splitext(filename)[0]
    return any((name_no_ext.endswith(fmt) for fmt in NATURAL_LANGUAGE_CAPTION_FORMATS))

def select_caption_text(lines: Sequence[str], source_path: str, enable_wildcard: bool) -> str:
    """Select sidecar content while preserving recognized multiline NLP captions."""
    if not lines:
        return ''
    full_text = ''.join(lines).strip()
    if is_merged_caption_text(full_text) or is_natural_language_caption_path(source_path):
        return full_text
    if enable_wildcard:
        return '\n'.join((line.strip() for line in lines if line.strip()))
    return lines[0].strip()

@lru_cache(maxsize=128)
def artist_tag_regex(artist_tag_format: str="@ {artist}") -> str:
    """Validate a literal tag template and return its single name capture."""
    if not isinstance(artist_tag_format, str):
        raise ValueError('artist_tag_format must contain exactly one {artist} placeholder')
    prefix, suffix, seen_artist = '', '', False
    try:
        for literal, field, spec, conversion in Formatter().parse(artist_tag_format):
            if seen_artist:
                suffix += literal
            else:
                prefix += literal
            if field is not None:
                if seen_artist or field != 'artist' or spec or conversion:
                    raise ValueError('expected exactly one plain artist placeholder')
                seen_artist = True
    except ValueError as error:
        raise ValueError('artist_tag_format must contain exactly one {artist} placeholder; escape literal braces as {{ and }}') from error
    if not seen_artist:
        raise ValueError('artist_tag_format must contain exactly one {artist} placeholder')
    if not prefix.strip() or any(char in prefix + suffix for char in ',\n\r'):
        raise ValueError('artist_tag_format needs a nonempty prefix and no commas or newlines')
    def literal(value):
        return ''.join(r'\s+' if part.isspace() else re.escape(part) for part in re.split(r'(\s+)', value) if part)
    return literal(unicodedata.normalize('NFKC', prefix)) + r'([^,\n]+?)' + literal(unicodedata.normalize('NFKC', suffix))


@lru_cache(maxsize=128)
def artist_field_pattern(artist_tag_format: str="@ {artist}"):
    # Capture 3 is the complete field; the template's name is capture 4.
    return re.compile(r'(^|[,\n]|[.!?]\s+)([ \t]*)(' + artist_tag_regex(artist_tag_format) + r')(?=[ \t]*(?:,|\n|$))', re.IGNORECASE | re.DOTALL)


def is_artist_style_tag(token: str, artist_tag_format: str="@ {artist}") -> bool:
    return artist_conditioning_name_from_tag(token, artist_tag_format) is not None


def artist_conditioning_name_from_tag(token: str, artist_tag_format: str="@ {artist}") -> Optional[str]:
    """Return the name from a complete field matching the configured template."""
    text = unicodedata.normalize('NFKC', str(token or '')).strip()
    match = re.fullmatch(artist_tag_regex(artist_tag_format), text, re.IGNORECASE | re.DOTALL)
    if match is None:
        return None
    name = re.sub('\\s+', ' ', match.group(1)).strip()
    return name if name and name != '@' else None

def partition_artist_conditioning_tags(tokens: Sequence[str], artist_tag_format: str="@ {artist}") -> Tuple[List[str], List[str]]:
    """Remove artist tag fields and preserve their order as library names."""
    kept = []
    artists = []
    for token in tokens:
        artist_name = artist_conditioning_name_from_tag(token, artist_tag_format)
        if artist_name is None:
            kept.append(token)
        else:
            artists.append(artist_name)
    return (kept, artists)

def extract_artist_conditioning_from_rendered_text(text: str, artist_tag_format: str="@ {artist}") -> Tuple[str, List[str]]:
    """Extract whole artist fields from an already rendered merged caption.

    Merged-caption modes can place tag fields after a comma, newline, or a
    completed sentence. Only fields using the configured literal prefix/suffix
    are recognized; matching text embedded in ordinary prose is ignored.
    """
    artists = []
    pattern = artist_field_pattern(artist_tag_format)

    def remove_match(match):
        artist_name = artist_conditioning_name_from_tag(match.group(3), artist_tag_format)
        if artist_name is None:
            return match.group(0)
        artists.append(artist_name)
        boundary = match.group(1)
        if boundary and boundary[0] in '.!?':
            if re.match('[ \\t]*\\r?\\n', text[match.end():]):
                return boundary.rstrip()
            return boundary
        if boundary == '\n':
            return '\n'
        return ''
    cleaned = pattern.sub(remove_match, str(text or ''))
    cleaned = re.sub('(?m)^[ \\t]*,[ \\t]*', '', cleaned)
    cleaned = re.sub(',[ \\t]*,+', ',', cleaned)
    cleaned = re.sub('([.!?])[ \\t]+,[ \\t]*', '\\1 ', cleaned)
    cleaned = re.sub('[ \\t]+(?=\\n|$)', '', cleaned)
    cleaned = re.sub('\\n{3,}', '\n\n', cleaned).strip(' ,\n\t')
    return (cleaned, artists)

def caption_with_artist_affixes(caption, prefix, suffix, artist_tag_format):
    """Keep explicit artist affixes separate from adjacent prose/tag fields."""
    prefix, prefix_names = extract_artist_conditioning_from_rendered_text(prefix or '', artist_tag_format)
    suffix, suffix_names = extract_artist_conditioning_from_rendered_text(suffix or '', artist_tag_format)
    text = ' '.join(part for part in (prefix, caption, suffix) if part)
    fields = [artist_tag_format.format(artist=name) for name in prefix_names + suffix_names]
    return ', '.join(([text] if text else []) + fields)


def normalize_anatomy_specific_tags(tags=None) -> List[str]:
    """Accept a TOML list or comma-separated CLI string; match whole tags only."""
    if tags is None:
        tags = DEFAULT_ANATOMY_SPECIFIC_TAGS
    elif isinstance(tags, str):
        tags = tags.split(',')
    normalized = list(dict.fromkeys((tag.strip().casefold() for tag in tags if tag.strip())))
    if not normalized or set(normalized) & set(ANATOMY_UMBRELLA_TAGS):
        raise ValueError("anatomy_specific_tags must contain specific labels, not umbrella tags ('worst quality', 'low quality'), and cannot be empty")
    return normalized

def restore_anatomy_labels_after_dropout(before: List[str], after: List[str], specific_tags=None) -> List[str]:
    """Keep an umbrella label OR all original specifics after tag dropout.

    Only conflicting dropout is repaired. Choose original umbrellas versus missing
    specifics with equal probability; use 'low quality' if no umbrella existed.
    `after` must be an order-preserving subsequence of `before`.
    """
    specific_tags = set(normalize_anatomy_specific_tags(specific_tags))
    original = {tag.strip().casefold() for tag in before}
    surviving = {tag.strip().casefold() for tag in after}
    umbrella_tags = set(ANATOMY_UMBRELLA_TAGS)
    if surviving & umbrella_tags:
        return after
    original_specifics = original & specific_tags
    missing_specifics = original_specifics - surviving
    original_umbrellas = original & umbrella_tags
    if not missing_specifics and (original_specifics or not original_umbrellas):
        return after
    add_low_quality = False
    if not original_specifics or random.random() < 0.5:
        restore = original_umbrellas
        add_low_quality = not original_umbrellas
    else:
        restore = missing_specifics
    result = []
    survivor_index = 0
    for tag in before:
        normalized = tag.strip().casefold()
        if survivor_index < len(after) and tag == after[survivor_index]:
            result.append(tag)
            survivor_index += 1
        elif add_low_quality and normalized in missing_specifics:
            result.append('low quality')
            add_low_quality = False
        elif normalized in restore:
            result.append(tag)
            restore.remove(normalized)
    return result

def extract_balance_artist_tags(caption: str, caption_separator: str=',', artist_tag_format: str="@ {artist}") -> List[str]:
    """Return canonical artist tags from every raw caption section, without RNG."""
    texts = list(parse_merged_caption_sections(caption).values()) if is_merged_caption_text(caption) else [caption]
    artists = set()
    for text in texts:
        if caption_separator and caption_separator != ',':
            text = str(text).replace(caption_separator, ',')
        _, names = extract_artist_conditioning_from_rendered_text(text, artist_tag_format)
        artists.update('@ ' + re.sub(r'\s+', ' ', name).strip().casefold() for name in names)
    return sorted(artists)


def is_merged_caption_text(caption: str) -> bool:
    if not caption:
        return False
    normalized = caption.lstrip('\ufeff\r\n \t')
    if not normalized:
        return False
    first_line = normalized.splitlines()[0].strip()
    return first_line in (MERGED_CAPTION_BEGIN, MERGED_CAPTION_V2_BEGIN, NLP_MERGED_CAPTION_BEGIN)

def parse_merged_caption_sections(caption: str) -> Dict[str, str]:
    lines = caption.lstrip('\ufeff\r\n \t').rstrip().splitlines()
    if not lines:
        return {}
    header = lines[0].strip()
    if header in (MERGED_CAPTION_V2_BEGIN, NLP_MERGED_CAPTION_BEGIN):
        if header == NLP_MERGED_CAPTION_BEGIN:
            format_name = 'Anime MultiCaptions V5'
            footer = NLP_MERGED_CAPTION_END
            begin_re = NLP_MERGED_CAPTION_SECTION_BEGIN_RE
            end_re = NLP_MERGED_CAPTION_SECTION_END_RE
            end_prefix = 'ANIME_MULTI_CAPTIONS_V5_SECTION_END'
        else:
            format_name = 'Booru Essence V2'
            footer = MERGED_CAPTION_END
            begin_re = MERGED_CAPTION_SECTION_BEGIN_RE
            end_re = MERGED_CAPTION_SECTION_END_RE
            end_prefix = 'BOORU_ESSENCE_SECTION_END'
        error_prefix = f'malformed {format_name} merged caption'
        if lines[-1].strip() != footer:
            raise ValueError(f'{error_prefix}: missing footer')
        sections: Dict[str, str] = {}
        index = 1
        while index < len(lines) - 1:
            marker = lines[index].strip()
            begin_match = begin_re.fullmatch(marker)
            if begin_match is None:
                raise ValueError(f'{error_prefix}: expected section begin marker at line {index + 1}')
            section_name = begin_match.group(1).strip()
            if not re.fullmatch('[A-Za-z0-9_]+', section_name):
                raise ValueError(f'{error_prefix}: invalid section name {section_name!r}')
            if section_name in sections:
                raise ValueError(f'{error_prefix}: duplicate section {section_name!r}')
            index += 1
            section_lines = []
            expected_end = f'<<<{end_prefix}:{section_name}>>>'
            while index < len(lines) - 1 and lines[index].strip() != expected_end:
                mismatched_end = end_re.fullmatch(lines[index].strip())
                if mismatched_end is not None:
                    raise ValueError(f'{error_prefix}: section {section_name!r} ended by {mismatched_end.group(1).strip()!r}')
                if begin_re.fullmatch(lines[index].strip()) is not None:
                    raise ValueError(f'{error_prefix}: nested begin marker in section {section_name!r}')
                section_lines.append(lines[index])
                index += 1
            if index >= len(lines) - 1:
                raise ValueError(f'{error_prefix}: missing end marker for section {section_name!r}')
            sections[section_name] = '\n'.join(section_lines).strip()
            index += 1
        return sections
    sections: Dict[str, str] = {}
    section_name = None
    section_lines = []
    for line in lines:
        begin_match = MERGED_CAPTION_SECTION_BEGIN_RE.match(line.strip())
        if begin_match:
            section_name = begin_match.group(1).strip()
            section_lines = []
            continue
        end_match = MERGED_CAPTION_SECTION_END_RE.match(line.strip())
        if end_match and section_name:
            sections[section_name] = '\n'.join(section_lines).strip()
            section_name = None
            section_lines = []
            continue
        if section_name:
            section_lines.append(line)
    return sections

def parse_merged_caption_mode_weights(mode_weights: Optional[str]) -> List[Tuple[str, float]]:
    if not mode_weights:
        mode_weights = MERGED_CAPTION_DEFAULT_MODE_WEIGHTS
    parsed = []
    for item in str(mode_weights).split(','):
        item = item.strip()
        if not item:
            continue
        if '=' in item:
            (mode, weight) = item.split('=', 1)
        elif ':' in item:
            (mode, weight) = item.split(':', 1)
        else:
            (mode, weight) = (item, '1')
        mode = mode.strip()
        try:
            weight = float(weight)
        except ValueError:
            continue
        if mode and weight > 0:
            parsed.append((mode, weight))
    return parsed or parse_merged_caption_mode_weights(MERGED_CAPTION_DEFAULT_MODE_WEIGHTS)

def parse_merged_caption_section_dropout(section_dropout: Optional[str]) -> Dict[str, float]:
    parsed = {}
    if not section_dropout:
        return parsed
    for item in str(section_dropout).split(','):
        item = item.strip()
        if not item:
            continue
        if '=' in item:
            (section, rate) = item.split('=', 1)
        elif ':' in item:
            (section, rate) = item.split(':', 1)
        else:
            continue
        section = section.strip()
        try:
            rate = float(rate)
        except ValueError:
            continue
        if section:
            parsed[section] = max(0.0, min(1.0, rate))
    return parsed

def merged_caption_section_dropout_rate(section_dropouts: Dict[str, float], section_name: str, fallback_rate: float) -> float:
    if section_name in section_dropouts:
        return section_dropouts[section_name]
    if '*' in section_dropouts:
        return section_dropouts['*']
    if 'default' in section_dropouts:
        return section_dropouts['default']
    return fallback_rate

def split_caption_atoms(text: str) -> List[str]:
    return [part.strip() for part in text.split(',') if part.strip()]

def split_caption_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    sentences = re.findall('[^.!?]+(?:[.!?]+|$)', text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]

def strip_caption_atom(text: str, atom: str) -> str:
    if not text or not atom:
        return text
    atom_re = re.escape(atom.strip())
    text = re.sub(f'^\\s*{atom_re}\\s*,\\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(f'\\s*,\\s*{atom_re}\\s*(?=,|$)', '', text, flags=re.IGNORECASE)
    return re.sub('\\s{2,}', ' ', text).strip(' ,')

def _format_scene_json_caption_value(value) -> str:
    """Convert one scene-JSON value to readable text without JSON framing."""
    if value is None:
        return ''
    if isinstance(value, str):
        return re.sub('\\s+', ' ', value).strip().replace('[', '').replace(']', '')
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        parts = []
        for (raw_name, nested_value) in value.items():
            name = str(raw_name).strip()
            if name.casefold() in MERGED_CAPTION_SCENE_JSON_EXCLUDED_FIELDS:
                continue
            formatted = _format_scene_json_caption_value(nested_value)
            if formatted:
                parts.append(f"{name.replace('_', ' ')}: {formatted}")
        return '; '.join(parts).replace('[', '').replace(']', '')
    if isinstance(value, (list, tuple)):
        formatted_items = [_format_scene_json_caption_value(item) for item in value]
        formatted_items = [item for item in formatted_items if item]
        separator = ' | ' if any((isinstance(item, dict) for item in value)) else ', '
        return separator.join(formatted_items).replace('[', '').replace(']', '')
    return re.sub('\\s+', ' ', str(value)).strip().replace('[', '').replace(']', '')

def scene_json_one_field_options(scene_json_text: str) -> List[str]:
    """Return uniformly selectable, formatted top-level scene-JSON fields."""
    try:
        scene = json.loads(scene_json_text)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError('scene_json_one_field requires a valid JSON object in the scene_json section') from error
    if not isinstance(scene, dict):
        raise ValueError('scene_json_one_field requires scene_json to contain a JSON object')
    options = []
    for (raw_name, value) in scene.items():
        name = str(raw_name).strip()
        if name.casefold() in MERGED_CAPTION_SCENE_JSON_EXCLUDED_FIELDS:
            continue
        formatted = _format_scene_json_caption_value(value)
        if formatted:
            option = f"{name.replace('_', ' ')}: {formatted}"
            options.append(option.replace('[', '').replace(']', ''))
    return options

def remove_null_nlp_caption_fields(text: str, source_mode: str) -> str:
    """Omit empty-value fields in formatted json_names/json_no_names text.

    Preserve the original spelling, whitespace, and nested layout of surviving
    fields. Prune parents whose children all disappear as well.
    """
    if source_mode not in ('json_names', 'json_no_names'):
        return text

    def prune(body):
        markers = sorted([*re.finditer('(?m)^([ \\t]*)[^\\s:\\r\\n][^:\\r\\n]*:[ \\t]*', body), *re.finditer('(?m)^([ \\t]*)\\d+\\.[ \\t]*$', body)], key=lambda match: match.start())
        if not markers:
            return '' if body.strip().casefold() in ('null', 'none') else body
        indent = min((len(match.group(1).expandtabs()) for match in markers))
        markers = [match for match in markers if len(match.group(1).expandtabs()) == indent]
        parts = [body[:markers[0].start()]]
        for (index, match) in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
            content = prune(body[match.end():end])
            if content.strip():
                parts.append(match.group(0) + content)
        return ''.join(parts)
    cleaned = prune(text)
    return cleaned if cleaned.strip() else ''

def nlp_caption_one_field_options(text: str, source_mode: str, include_preamble: bool=False) -> List[str]:
    """Return complete non-empty top-level fields or Markdown heading blocks.

    The source is already formatted training text. Preserve a selected field's
    label, multiline content, and nested structure rather than decoding JSON.
    Preambles without a field/heading are not selectable fields. They can be
    retained explicitly when splitting a full section for interleaving.
    """
    text = remove_null_nlp_caption_fields(text, source_mode)
    if '_' + source_mode in NATURAL_LANGUAGE_CAPTION_MD_FORMATS:
        markers = list(re.finditer('(?m)^(?:\\d+\\.[ \\t]*)?(#{1,6})[ \\t]+[^\\n]+', text))
        if markers:
            depth = min((len(match.group(1)) for match in markers))
            markers = [match for match in markers if len(match.group(1)) == depth]
        else:
            markers = []
    else:
        markers = []
    if not markers:
        markers = sorted([*re.finditer('(?m)^([ \\t]*)[^\\s:\\r\\n][^:\\r\\n]*:[ \\t]*', text), *re.finditer('(?m)^([ \\t]*)\\d+\\.[ \\t]*$', text)], key=lambda match: match.start())
        if markers:
            indent = min((len(match.group(1).expandtabs()) for match in markers))
            markers = [match for match in markers if len(match.group(1).expandtabs()) == indent]
    if not markers:
        return [text.strip()] if include_preamble and text.strip() else []
    preamble = text[:markers[0].start()].strip()
    options = [preamble] if include_preamble and preamble else []
    for (index, match) in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        if text[match.end():end].strip():
            options.append(text[match.start():end].strip())
    return options

def caption_with_newline_spaces(text: str) -> str:
    """Keep tokens separated even when a tokenizer discards newline characters."""
    return re.sub('(\\S)[ \\t]*\\n', '\\1 \\n', text.replace('\r\n', '\n'))

def split_nlp_caption_sentences(text: str) -> List[str]:
    """Split prose without breaking initials and common abbreviations."""
    abbreviations = {'e.g', 'i.e', 'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'no'}
    units = []
    start = 0
    for boundary in re.finditer('[.!?]+(?=\\s+|$)', text):
        if boundary.group(0) == '.':
            word_match = re.search('([A-Za-z]+)$', text[start:boundary.start()])
            word = word_match.group(1) if word_match else ''
            if len(word) == 1 and word.isupper() or word.casefold() in abbreviations:
                continue
        units.append(text[start:boundary.end()].strip())
        start = boundary.end()
    if text[start:].strip():
        units.append(text[start:].strip())
    return [unit for unit in units if unit]

def merged_caption_interleaving_blocks(text: str, mode: str, is_nlp_container: bool) -> List[Tuple[str, bool]]:
    """Expose individual tags and intact NLP blocks after their own dropout."""
    if not text.strip():
        return []
    if mode == 'tags' or (is_nlp_container and mode == 'chars'):
        return [(tag, True) for tag in split_caption_atoms(text)]
    if mode == 'midjourney_caption':
        if ';' not in text:
            return [(tag, True) for tag in split_caption_atoms(text)]
        return [(part.strip(), False) for part in text.split(';') if part.strip()]
    if is_nlp_container and (mode in NLP_MERGED_CAPTION_MODES or mode in NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES):
        source_mode = NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES.get(mode, mode)
        if '_' + source_mode in NATURAL_LANGUAGE_CAPTION_JSON_FORMATS + NATURAL_LANGUAGE_CAPTION_MD_FORMATS:
            return [(block, False) for block in nlp_caption_one_field_options(text, source_mode, include_preamble=True)]
        return [(sentence, False) for sentence in split_nlp_caption_sentences(text)]
    if mode in ('long_caption', 'brief_summary', '10_word_summary'):
        return [(sentence, False) for sentence in split_nlp_caption_sentences(text)]
    return [(text, False)]

def join_merged_caption_blocks(blocks: List[Tuple[str, bool]]) -> str:
    """Comma-join adjacent tag atoms and newline-separate intact NLP blocks."""
    parts = []
    tags = []
    for (text, is_tag) in blocks:
        if not text.strip():
            continue
        if is_tag:
            tags.append(text.strip())
        else:
            if tags:
                parts.append(', '.join(tags))
                tags = []
            parts.append(text.strip())
    if tags:
        parts.append(', '.join(tags))
    return '\n'.join(parts)

def merged_caption_mode_text_options(sections: Dict[str, str], mode: str, options=None) -> List[str]:
    """Resolve a real or virtual merged-caption mode without consuming RNG."""
    if mode == MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE:
        scene_json_text = sections.get('scene_json', '')
        return scene_json_one_field_options(scene_json_text) if scene_json_text else []
    source_mode = NLP_MERGED_CAPTION_ONE_FIELD_MODES.get(mode, NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES.get(mode))
    if source_mode is not None:
        fields = nlp_caption_one_field_options(sections.get(source_mode, ''), source_mode)
        if options is not None and mode in NLP_MERGED_CAPTION_ONE_FIELD_MODES:
            from library import merged_caption_options as policy
            fields = [field for field in fields if policy.field_weight(field, options) > 0]
        return fields
    text = sections.get(mode, '')
    text = remove_null_nlp_caption_fields(text, mode)
    return [text] if text else []

def merged_caption_mode_is_available(sections: Dict[str, str], mode: str, options=None) -> bool:
    """Check mode eligibility without parsing a large scene JSON unnecessarily."""
    if mode == MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE:
        return bool(sections.get('scene_json'))
    if mode in ('json_names', 'json_no_names') or mode in NLP_MERGED_CAPTION_ONE_FIELD_MODES or mode in NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES:
        return bool(merged_caption_mode_text_options(sections, mode, options))
    return bool(sections.get(mode))

def nlp_select_n_fields_weighted_options(fields: List[str], max_options: int=128) -> List[Tuple[str, float]]:
    """Estimate count-uniform field selections for deterministic length bucketing.

    Enumerate all subsets for small pools. For larger pools, bound work with
    deterministic representative subsets per count. Every count retains 1/N
    probability; this local RNG never changes runtime caption selection.
    """
    fields = [field for field in fields if field]
    if not fields:
        return [('', 1.0)]
    field_count = len(fields)
    per_count_limit = max(1, max_options // field_count)
    local_rng = random.Random(0)
    weighted_options = []
    for keep_count in range(1, field_count + 1):
        combination_count = math.comb(field_count, keep_count)
        if combination_count <= per_count_limit:
            selections = list(combinations(range(field_count), keep_count))
        else:
            selections = []
            seen = set()
            while len(selections) < per_count_limit:
                selection = tuple(sorted(local_rng.sample(range(field_count), keep_count)))
                if selection not in seen:
                    seen.add(selection)
                    selections.append(selection)
        probability = 1.0 / (field_count * len(selections))
        weighted_options.extend((('\n\n'.join((fields[index] for index in selection)), probability) for selection in selections))
    return weighted_options

def choose_merged_caption_modes(sections: Dict[str, str], mode_weights: Optional[str], options=None) -> List[str]:
    candidates = []
    weights = []
    for (mode, weight) in parse_merged_caption_mode_weights(mode_weights):
        mode_sections = [part.strip() for part in mode.split('+') if part.strip()]
        if mode_sections and all((merged_caption_mode_is_available(sections, name, options) for name in mode_sections)):
            candidates.append(mode_sections)
            weights.append(weight)
    if not candidates:
        for fallback in ('tags', 'midjourney_caption', 'brief_summary', 'long_caption', '10_word_summary', MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE, *NLP_MERGED_CAPTION_MODES):
            if merged_caption_mode_is_available(sections, fallback, options):
                return [fallback]
        return []
    return random.choices(candidates, weights=weights, k=1)[0]

def dropout_caption_units(units: List[str], dropout_rate: float) -> List[str]:
    if dropout_rate <= 0:
        return units
    return [unit for unit in units if random.random() >= dropout_rate]

def insert_movable_units(units: List[str], movable_units: List[str], shuffle_all: bool) -> List[str]:
    units = [unit for unit in units if unit]
    movable_units = [unit for unit in movable_units if unit]
    random.shuffle(movable_units)
    if shuffle_all:
        combined = units + movable_units
        random.shuffle(combined)
        return combined
    for unit in movable_units:
        insert_at = random.randint(0, len(units))
        units.insert(insert_at, unit)
    return units

def insert_aux_block(units: List[str], aux_units: List[str], shuffle_all: bool) -> Tuple[List[str], Optional[str]]:
    units = [unit for unit in units if unit]
    aux_units = [unit for unit in aux_units if unit]
    if not aux_units:
        return (units, None)
    random.shuffle(aux_units)
    aux_block = ', '.join(aux_units)
    if shuffle_all:
        units.append(aux_block)
        random.shuffle(units)
    else:
        insert_at = random.randint(0, len(units))
        units.insert(insert_at, aux_block)
    return (units, aux_block)

def is_aux_unit(unit: str, aux_units: List[str]) -> bool:
    return unit.strip().lower() in {aux.strip().lower() for aux in aux_units}

def join_units_with_aux_groups(units: List[str], aux_units: List[str], separator: str, comma_before_following_body: bool=False) -> str:
    rendered = []
    i = 0
    while i < len(units):
        unit = units[i]
        if is_aux_unit(unit, aux_units):
            aux_group = []
            while i < len(units) and is_aux_unit(units[i], aux_units):
                aux_group.append(units[i])
                i += 1
            phrase = ', '.join(aux_group)
            if comma_before_following_body and i < len(units) and (not is_aux_unit(units[i], aux_units)):
                phrase += ','
            rendered.append(phrase)
            continue
        rendered.append(unit)
        i += 1
    return separator.join(rendered)

def merged_aux_units(sections: Dict[str, str]) -> List[str]:
    return [unit for (_, unit) in merged_aux_named_units(sections)]

def merged_aux_named_units(sections: Dict[str, str]) -> List[Tuple[str, str]]:
    units = [('trigger', line.strip()) for line in sections.get('trigger', '').splitlines() if line.strip()]
    units.extend([('quality_tags', sections.get('quality_tags', '').strip()), ('date_tags', sections.get('date_tags', '').strip())])
    extra_tags = dict.fromkeys((tag.strip() for tag in sections.get('__dataset_extra_tags', '').replace('\n', ',').split(',') if tag.strip()))
    units.extend((('extra_tags', tag) for tag in extra_tags))
    return [(name, unit) for (name, unit) in units if unit]

def dropout_merged_aux_units(named_units: List[Tuple[str, str]], section_dropouts: Dict[str, float], fallback_rate: float) -> List[str]:
    kept = []
    for (section_name, unit) in named_units:
        rate = merged_caption_section_dropout_rate(section_dropouts, section_name, fallback_rate)
        if rate <= 0 or random.random() >= rate:
            kept.append(unit)
    return kept

def remove_merged_aux_from_text(text: str, aux_units: List[str]) -> str:
    for aux in aux_units:
        text = strip_caption_atom(text, aux)
    return text.strip()

def render_merged_tags_section(text: str, aux_units: List[str], shuffle_caption: bool, dropout_rate: float, remove_units: Optional[List[str]]=None) -> str:
    text = remove_merged_aux_from_text(text, remove_units or aux_units)
    units = split_caption_atoms(text)
    units = dropout_caption_units(units, dropout_rate)
    units = insert_movable_units(units, aux_units, shuffle_caption)
    return join_units_with_aux_groups(units, aux_units, ', ')

def render_merged_midjourney_section(text: str, aux_units: List[str], shuffle_caption: bool, dropout_rate: float, remove_units: Optional[List[str]]=None) -> str:
    text = remove_merged_aux_from_text(text, remove_units or aux_units)
    separator = ', '
    if ';' in text:
        units = [part.strip(' ;') for part in text.split(';') if part.strip(' ;')]
        separator = '; '
        units = dropout_caption_units(units, dropout_rate)
        (units, aux_block) = insert_aux_block(units, aux_units, shuffle_caption)
        grouped_aux_units = aux_units + ([aux_block] if aux_block else [])
        return join_units_with_aux_groups(units, grouped_aux_units, separator)
    else:
        units = split_caption_atoms(text)
    units = dropout_caption_units(units, dropout_rate)
    units = insert_movable_units(units, aux_units, shuffle_caption)
    return join_units_with_aux_groups(units, aux_units, separator)

def render_merged_brief_section(text: str, aux_units: List[str], shuffle_caption: bool, dropout_rate: float, remove_units: Optional[List[str]]=None) -> str:
    text = remove_merged_aux_from_text(text, remove_units or aux_units)
    units = split_caption_sentences(text)
    units = dropout_caption_units(units, dropout_rate)
    (units, aux_block) = insert_aux_block(units, aux_units, False)
    grouped_aux_units = aux_units + ([aux_block] if aux_block else [])
    return join_units_with_aux_groups(units, grouped_aux_units, ' ', True)

def compile_nlp_caption_filter_pattern(terms: str):
    """Compile literal comma-separated words/phrases, matching whole words."""
    alternatives = []
    for term in str(terms or '').split(','):
        term = unicodedata.normalize('NFKC', term).strip()
        if term:
            parts = re.split('[\\s_-]+', term)
            alternatives.append('[\\s_-]+'.join((re.escape(part) for part in parts)))
    if not alternatives:
        return None
    return re.compile('(?<!\\w)(?:' + '|'.join(dict.fromkeys(alternatives)) + ')(?!\\w)', re.IGNORECASE)

def get_nlp_caption_filter_pattern(subset):
    if not getattr(subset, 'enable_nlp_caption_filter', False):
        return None
    pattern = getattr(subset, '_nlp_caption_filter_pattern', None)
    if pattern is None:
        pattern = compile_nlp_caption_filter_pattern(getattr(subset, 'nlp_caption_filter_terms', ''))
    if pattern is None:
        raise ValueError('enable_nlp_caption_filter requires non-empty nlp_caption_filter_terms')
    return pattern

def nlp_caption_unit_matches_filter(text: str, pattern) -> bool:
    return pattern is not None and pattern.search(unicodedata.normalize('NFKC', text)) is not None

def render_merged_nlp_section(text: str, mode: str, shuffle_caption: bool, dropout_rate: float, nlp_filter_pattern=None) -> str:
    """Process formatted NLP text while keeping headings/labels with their bodies.

    The exporter has already converted JSON source columns to training text.
    Never decode those sections as JSON or infer trailing metadata from prose.
    """
    text = remove_null_nlp_caption_fields(text, mode)
    if not shuffle_caption and dropout_rate <= 0 and (not nlp_caption_unit_matches_filter(text, nlp_filter_pattern)):
        return text.strip()

    def sentences(body):
        units = split_nlp_caption_sentences(body)
        units = dropout_caption_units([unit for unit in units if unit and (not nlp_caption_unit_matches_filter(unit, nlp_filter_pattern))], dropout_rate)
        if shuffle_caption:
            random.shuffle(units)
        return ' '.join(units)

    def paragraphs(body):
        rendered = []
        for paragraph in re.split('\\n[ \\t]*\\n', body):
            if not paragraph.strip():
                continue
            markers = list(re.finditer('(?m)^([ \\t]*)(?:[-*+]|\\d+\\.)[ \\t]+', paragraph))
            if markers:
                indent = min((len(match.group(1).expandtabs()) for match in markers))
                markers = [match for match in markers if len(match.group(1).expandtabs()) == indent]
                preamble = sentences(paragraph[:markers[0].start()])
                items = [paragraph[match.start():markers[index + 1].start() if index + 1 < len(markers) else len(paragraph)].rstrip() for (index, match) in enumerate(markers)]
                items = dropout_caption_units([item for item in items if not nlp_caption_unit_matches_filter(item, nlp_filter_pattern)], dropout_rate)
                if shuffle_caption:
                    random.shuffle(items)
                result = '\n'.join(([preamble] if preamble else []) + items)
            else:
                result = sentences(paragraph)
            if result:
                rendered.append(result)
        if shuffle_caption:
            random.shuffle(rendered)
        return '\n\n'.join(rendered)

    def markdown(body):
        headings = list(re.finditer('(?m)^(?:\\d+\\.[ \\t]*)?(#{1,6})[ \\t]+[^\\n]+', body))
        if not headings:
            return paragraphs(body)
        depth = min((len(match.group(1)) for match in headings))
        headings = [match for match in headings if len(match.group(1)) == depth]
        preamble = paragraphs(body[:headings[0].start()])
        blocks = []
        for (index, match) in enumerate(headings):
            if nlp_caption_unit_matches_filter(match.group(0), nlp_filter_pattern):
                continue
            end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
            content = markdown(body[match.end():end])
            if content:
                blocks.append(match.group(0) + '\n' + content)
        if shuffle_caption:
            random.shuffle(blocks)
        return '\n\n'.join(([preamble] if preamble else []) + blocks)

    def labelled(body):
        fields = sorted([*re.finditer('(?m)^([ \\t]*)[^\\s:\\r\\n][^:\\r\\n]*:[ \\t]*', body), *re.finditer('(?m)^([ \\t]*)\\d+\\.[ \\t]*$', body)], key=lambda match: match.start())
        if not fields:
            return paragraphs(body)
        indent = min((len(match.group(1).expandtabs()) for match in fields))
        fields = [match for match in fields if len(match.group(1).expandtabs()) == indent]
        preamble = paragraphs(body[:fields[0].start()])
        blocks = []
        for (index, match) in enumerate(fields):
            if nlp_caption_unit_matches_filter(match.group(0), nlp_filter_pattern):
                continue
            end = fields[index + 1].start() if index + 1 < len(fields) else len(body)
            value = body[match.end():end].rstrip()
            content = labelled(value.lstrip('\r\n'))
            if content:
                separator = '\n' if value.startswith(('\n', '\r')) else ' '
                blocks.append(match.group(0).rstrip() + separator + content)
        if shuffle_caption:
            random.shuffle(blocks)
        return '\n'.join(([preamble] if preamble else []) + blocks)
    if '_' + mode in NATURAL_LANGUAGE_CAPTION_MD_FORMATS:
        return markdown(text).strip()
    if '_' + mode in NATURAL_LANGUAGE_CAPTION_JSON_FORMATS:
        return labelled(text).strip()
    return paragraphs(text).strip()

def filter_merged_caption_mode_options(sections, mode, options, nlp_filter_pattern, is_nlp_container):
    """Filter deterministic body options; keep metadata and mode weights intact."""
    if nlp_filter_pattern is None or not options:
        return options
    if mode == MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE or mode in NLP_MERGED_CAPTION_ONE_FIELD_MODES or mode in NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES:
        return [option for option in options if not nlp_caption_unit_matches_filter(option, nlp_filter_pattern)] or ['']
    if is_nlp_container and mode in NLP_MERGED_CAPTION_MODES and (mode != 'chars'):
        return [render_merged_nlp_section(option, mode, False, 0, nlp_filter_pattern) for option in options]
    if mode in ('long_caption', 'brief_summary', '10_word_summary', 'midjourney_caption'):
        filtered = []
        for option in options:
            body = remove_merged_aux_from_text(option, merged_aux_units(sections))
            if mode == 'midjourney_caption':
                separator = '; ' if ';' in body else ', '
                units = [part.strip() for part in body.split(';' if ';' in body else ',') if part.strip()]
            else:
                separator = ' '
                units = split_caption_sentences(body)
            filtered.append(separator.join((unit for unit in units if not nlp_caption_unit_matches_filter(unit, nlp_filter_pattern))))
        return filtered
    return options

def get_merged_caption_options(subset):
    if hasattr(subset, '_merged_caption_options'):
        return subset._merged_caption_options
    from library import merged_caption_options as policy
    values = policy.options_for(subset)
    if any((getattr(subset, key, default) != default for (key, default) in policy.DEFAULTS.items())) or any((name in getattr(subset, 'merged_caption_mode_weights', '') for name in ('tags_sparse', 'nlp_brief'))):
        return values
    return None

def render_merged_caption_text(caption: str, mode_weights: Optional[str], section_dropout: Optional[str], shuffle_caption: bool, dropout_rate: float, nlp_filter_pattern=None, options=None, diagnostics=None, artist_tag_format=None) -> str:
    is_nlp_container = caption.lstrip('\ufeff\r\n \t').partition('\n')[0].strip() == NLP_MERGED_CAPTION_BEGIN
    if options is None and any((name in (mode_weights or '') for name in ('tags_sparse', 'nlp_brief'))):
        from library import merged_caption_options as policy
        from types import SimpleNamespace
        options = policy.options_for(SimpleNamespace(merged_caption_mode_weights=mode_weights or ''))
    sections = parse_merged_caption_sections(caption)
    if options is not None:
        from library import merged_caption_options as policy
        sections = policy.prepare(sections, options, globals(), nlp_filter_pattern, diagnostics) if is_nlp_container else policy.with_extra_tags(dict(sections, tags_sparse=sections.get('tags', '')), options)
    modes = choose_merged_caption_modes(sections, mode_weights) if options is None else choose_merged_caption_modes(sections, mode_weights, options)
    if diagnostics is not None:
        diagnostics['surviving_modes'] = []
        diagnostics['selected_fields'] = []
    if not modes:
        return ''
    section_dropouts = parse_merged_caption_section_dropout(section_dropout)
    protected_artists = []
    header_blocks = []
    header_dropout = bool(options and options.get('merged_caption_nlp_header_dropout', 0) > 0)
    def protect_artists(text):
        if artist_tag_format is None:
            return text
        cleaned, names = extract_artist_conditioning_from_rendered_text(text, artist_tag_format)
        protected_artists.extend(names)
        return cleaned
    def finish(text):
        if header_dropout:
            text = policy.drop_nlp_headers(text, header_blocks, sections, options, globals(), diagnostics)
        names = list(dict.fromkeys(protected_artists))
        fields = [artist_tag_format.format(artist=name) for name in names]
        return ', '.join(([text] if text else []) + fields)
    all_aux_named_units = [(name, protect_artists(unit)) for name, unit in merged_aux_named_units(sections)]
    all_aux_named_units = [(name, unit) for name, unit in all_aux_named_units if unit]
    all_aux_units = [unit for (_, unit) in all_aux_named_units]
    aux_units = dropout_merged_aux_units(all_aux_named_units, section_dropouts, dropout_rate)
    rendered_parts = []
    tag_parts = []
    interleaving_blocks = []
    for mode in modes:
        section_options = merged_caption_mode_text_options(sections, mode, options)
        section_options = filter_merged_caption_mode_options(sections, mode, section_options, nlp_filter_pattern, is_nlp_container)
        if not section_options:
            continue
        section_aux = aux_units if len(modes) == 1 else []
        section_dropout_rate = merged_caption_section_dropout_rate(section_dropouts, mode, dropout_rate)
        if mode in NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES:
            fields = [field for field in section_options if field]
            if fields:
                keep_count = random.randint(1, len(fields))
                selected_indices = sorted(random.sample(range(len(fields)), keep_count))
                selected_fields = dropout_caption_units([protect_artists(fields[index]) for index in selected_indices], section_dropout_rate)
            else:
                selected_fields = []
            if header_dropout and len(modes) > 1:
                header_blocks.extend((field, mode) for field in selected_fields)
            rendered = join_units_with_aux_groups(insert_movable_units(selected_fields, section_aux, shuffle_caption), section_aux, '\n\n')
            if diagnostics is not None and selected_fields:
                diagnostics['surviving_modes'].append(mode)
                diagnostics['selected_fields'].extend((field.splitlines()[0] for field in selected_fields))
            if rendered:
                rendered_parts.append(rendered)
                if shuffle_caption and len(modes) > 1:
                    interleaving_blocks.extend(merged_caption_interleaving_blocks(rendered, mode, is_nlp_container) if options is None else policy.interleaving(rendered, mode, is_nlp_container, options, globals()))
            continue
        section_text = random.choices(section_options, weights=[policy.field_weight(field, options) for field in section_options], k=1)[0] if options is not None and mode in NLP_MERGED_CAPTION_ONE_FIELD_MODES and any(section_options) else random.choice(section_options) if mode == MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE or mode in NLP_MERGED_CAPTION_ONE_FIELD_MODES else section_options[0]
        section_text = protect_artists(section_text)
        if diagnostics is not None and mode in NLP_MERGED_CAPTION_ONE_FIELD_MODES and section_text:
            diagnostics['selected_fields'].append(section_text.splitlines()[0])
        body_survived = False
        body_for_headers = None
        if mode in ('tags', 'tags_sparse') or (is_nlp_container and mode == 'chars'):
            if mode == 'tags_sparse':
                section_text = policy.sparse(section_text, sections, options, globals(), section_dropout_rate)
                section_dropout_rate = 0
                if diagnostics is not None:
                    diagnostics['sparse_tag_count'] = len(split_caption_atoms(section_text))
            rendered = render_merged_tags_section(section_text, section_aux, shuffle_caption, section_dropout_rate, all_aux_units)
            body_survived = bool(remove_merged_aux_from_text(rendered, aux_units))
            if rendered:
                tag_parts.append(rendered)
        elif is_nlp_container and mode in NLP_MERGED_CAPTION_MODES:
            rendered = render_merged_nlp_section(section_text, mode, shuffle_caption, section_dropout_rate) if options is None else policy.render_body(section_text, mode, shuffle_caption, section_dropout_rate, options, globals())
            body_survived = bool(rendered)
            body_for_headers = rendered
            body_parts = [rendered] if rendered else []
            rendered = join_units_with_aux_groups(insert_movable_units(body_parts, section_aux, shuffle_caption), section_aux, '\n')
        elif mode == 'midjourney_caption':
            rendered = render_merged_midjourney_section(section_text, section_aux, shuffle_caption, section_dropout_rate, all_aux_units)
            body_survived = bool(remove_merged_aux_from_text(rendered, aux_units))
        elif mode in ('brief_summary', 'long_caption', '10_word_summary'):
            rendered = render_merged_brief_section(section_text, section_aux, shuffle_caption, section_dropout_rate, all_aux_units)
            body_survived = bool(remove_merged_aux_from_text(rendered, aux_units))
        else:
            if section_dropout_rate > 0 and random.random() < section_dropout_rate:
                rendered = ''
            else:
                rendered = section_text.strip()
            body_survived = bool(rendered)
            body_for_headers = rendered
            opaque_parts = [rendered] if rendered else []
            rendered = join_units_with_aux_groups(insert_movable_units(opaque_parts, section_aux, shuffle_caption), section_aux, '\n')
        if diagnostics is not None and body_survived:
            diagnostics['surviving_modes'].append(mode)
        if rendered:
            if header_dropout and len(modes) > 1 and body_for_headers is not None:
                header_blocks.append((body_for_headers, mode))
            rendered_parts.append(rendered)
            if shuffle_caption and len(modes) > 1:
                interleaving_blocks.extend(merged_caption_interleaving_blocks(rendered, mode, is_nlp_container) if options is None else policy.interleaving(rendered, mode, is_nlp_container, options, globals()))
    if len(modes) > 1:
        if shuffle_caption:
            interleaving_blocks.extend(((unit, True) for unit in aux_units))
            random.shuffle(interleaving_blocks)
            return finish(caption_with_newline_spaces(join_merged_caption_blocks(interleaving_blocks)))
        rendered_parts = insert_movable_units(rendered_parts, aux_units, False)
    return finish(caption_with_newline_spaces(join_units_with_aux_groups(rendered_parts, aux_units + tag_parts, '\n').strip()))

def apply_artist_balance_repeats(image_infos: Sequence[ImageInfo], subset) -> Dict[str, object]:
    """Increase per-image repeats to balance ``@ artist`` frequencies within one subset."""
    setting = getattr(subset, 'artist_balance_repeats', False)
    if not setting:
        return {'enabled': False, 'added_repeats': 0, 'artist_count': 0}
    max_multiplier = None if setting is True else int(setting)
    if max_multiplier is not None and max_multiplier < 1:
        raise ValueError('artist_balance_repeats must be false, true, or a positive integer')
    images_by_artist: Dict[str, List[ImageInfo]] = {}
    for info in image_infos:
        artists = extract_balance_artist_tags(info.caption, getattr(subset, 'caption_separator', ','), getattr(subset, 'artist_tag_format', '@ {artist}'))
        for artist in artists:
            images_by_artist.setdefault(artist, []).append(info)
    if not images_by_artist:
        logger.warning("artist_balance_repeats is enabled for subset %r, but no '@ artist' caption tags were found.", getattr(subset, 'image_dir', None) or getattr(subset, 'metadata_file', None))
        return {'enabled': True, 'added_repeats': 0, 'artist_count': 0}
    target_count = max((len(infos) for infos in images_by_artist.values()))
    multipliers = {info.image_key: 1 for info in image_infos}
    for (artist, artist_infos) in sorted(images_by_artist.items()):
        artist_infos = sorted(artist_infos, key=lambda info: hashlib.sha256(f'{artist}\x00{info.image_key}'.encode('utf-8')).digest())
        artist_target = target_count
        if max_multiplier is not None:
            artist_target = min(artist_target, len(artist_infos) * max_multiplier)
        (quotient, remainder) = divmod(artist_target, len(artist_infos))
        for (index, info) in enumerate(artist_infos):
            multiplier = quotient + (1 if index < remainder else 0)
            multipliers[info.image_key] = max(multipliers[info.image_key], multiplier)
    added_repeats = 0
    base_repeats = int(getattr(subset, 'num_repeats', 1))
    for info in image_infos:
        old_repeats = info.num_repeats
        info.num_repeats = base_repeats * multipliers[info.image_key]
        added_repeats += info.num_repeats - old_repeats
    effective_counts = {artist: sum((info.num_repeats for info in infos)) for (artist, infos) in images_by_artist.items()}
    source_counts = {artist: len(infos) for (artist, infos) in images_by_artist.items()}
    summary = {'enabled': True, 'artist_count': len(images_by_artist), 'source_min': min(source_counts.values()), 'source_max': max(source_counts.values()), 'effective_min': min(effective_counts.values()), 'effective_max': max(effective_counts.values()), 'added_repeats': added_repeats, 'max_multiplier': max_multiplier}
    logger.info('artist repeat balancing for subset %r: artists=%d, source_count=%d..%d, effective_count=%d..%d, added_samples=%d, multiplier_cap=%s', getattr(subset, 'image_dir', None) or getattr(subset, 'metadata_file', None), summary['artist_count'], summary['source_min'], summary['source_max'], summary['effective_min'], summary['effective_max'], summary['added_repeats'], summary['max_multiplier'] if summary['max_multiplier'] is not None else 'none')
    subset.artist_balance_summary = summary
    return summary

def should_remove_by_caption_filter(subset, caption: str, absolute_path: str) -> Optional[int]:
    caption = caption or ''
    for (i, rule) in enumerate(getattr(subset, 'remove_filter', []) or []):
        haystack = caption if rule['case_sensitive'] else caption.lower()
        needles = rule['contains'] if rule['case_sensitive'] else [s.lower() for s in rule['contains']]
        if all((needle in haystack for needle in needles)):
            key = f'{i}\x00{absolute_path}\x00{caption}'.encode('utf-8', errors='replace')
            score = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') / float(1 << 64)
            if score < rule['rate']:
                return i
    return None

def filter_samples_by_caption(subset, img_paths: List[str], captions: List[str], sizes: List[Optional[Tuple[int, int]]]) -> Tuple[List[str], List[str], List[Optional[Tuple[int, int]]], int]:
    if not getattr(subset, 'remove_filter', None):
        return (img_paths, captions, sizes, 0)
    kept_paths = []
    kept_captions = []
    kept_sizes = []
    removed = 0
    removed_by_rule = [0] * len(subset.remove_filter)
    for (img_path, caption, size) in zip(img_paths, captions, sizes):
        rule_index = should_remove_by_caption_filter(subset, caption, img_path)
        if rule_index is None:
            kept_paths.append(img_path)
            kept_captions.append(caption)
            kept_sizes.append(size)
        else:
            removed += 1
            removed_by_rule[rule_index] += 1
    if removed:
        details = ', '.join((f'rule {i}: {count}' for (i, count) in enumerate(removed_by_rule) if count))
        logger.info(f'remove_filter dropped {removed}/{len(img_paths)} samples from {subset.image_dir} ({details})')
    return (kept_paths, kept_captions, kept_sizes, removed)

def process_caption(self, subset: BaseSubset, caption, absolute_path, return_artist_conditioning: bool=False):
    artist_conditioning_names = []
    artist_tag_format = getattr(subset, 'artist_tag_format', '@ {artist}')
    artist_tag_regex(artist_tag_format)
    artist_dropout_rate = getattr(subset, 'artist_tag_dropout_rate', None)
    if artist_dropout_rate is None:
        artist_dropout_rate = subset.caption_tag_dropout_rate
    if not 0 <= artist_dropout_rate <= 1:
        raise ValueError('artist_tag_dropout_rate must be between 0 and 1')
    is_merged_caption_input = is_merged_caption_text(caption)
    if not is_merged_caption_input:
        caption = caption_with_artist_affixes(caption, subset.caption_prefix, subset.caption_suffix, artist_tag_format)
    caption_before_dropout = caption
    is_drop_out = subset.caption_dropout_rate > 0 and random.random() < subset.caption_dropout_rate
    is_drop_out = is_drop_out or (subset.caption_dropout_every_n_epochs > 0 and self.current_epoch % subset.caption_dropout_every_n_epochs == 0)
    if is_drop_out:
        if self.log_caption_dropout:
            logger.info(f'Caption dropout applied. Original caption: "{caption_before_dropout}" -> ""')
        caption = ''
    else:

        def extract_tags_local(text):
            rating_match = re.search('(?i)(?<!\\w)Rating:', text)
            if rating_match is not None:
                rating_idx = rating_match.start()
            else:
                tag_marker_pattern = '(?im)(?:^|[.!?]\\s+|[,\\n]\\s*)((?:masterpiece|best quality|low quality|worst quality|newest|new|oldest|old))(?=\\s*(?:,|$))'
                marker_matches = list(re.finditer(tag_marker_pattern, text))
                rating_idx = marker_matches[0].start(1) if marker_matches else -1
            if rating_idx == -1:
                artist_matches = list(artist_field_pattern(artist_tag_format).finditer(text))
                rating_idx = artist_matches[0].start(3) if artist_matches else -1
            if rating_idx != -1:
                last_dot = text.rfind('.', 0, rating_idx)
                last_nl = text.rfind('\n', 0, rating_idx)
                boundary = max(last_dot, last_nl)
                if boundary != -1:
                    desc = text[:boundary + 1].strip()
                    tags = text[boundary + 1:].strip()
                    tags = tags.lstrip(' ,.-')
                    return (desc, tags)
                else:
                    return ('', text.strip())
            last_nl = text.rfind('\n')
            if last_nl != -1:
                after_nl = text[last_nl + 1:].strip()
                if after_nl.count(',') >= 1 and (not after_nl.endswith('.')):
                    return (text[:last_nl].strip(), after_nl)
            last_dot = text.rfind('.')
            if last_dot != -1:
                after_dot = text[last_dot + 1:].strip()
                if after_dot.count(',') >= 1:
                    return (text[:last_dot + 1].strip(), after_dot)
            return (text, '')

        def shuffle_sentences_local(text):
            if not text:
                return text
            abbreviations = {'e.g', 'i.e', 'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'no'}
            sentences = []
            sentence_start = 0
            for boundary in re.finditer('[.!?]+(?=\\s+|$)', text):
                punctuation = boundary.group(0)
                if punctuation == '.':
                    prefix = text[sentence_start:boundary.start()]
                    previous_word_match = re.search('([A-Za-z]+)$', prefix)
                    previous_word = previous_word_match.group(1) if previous_word_match else ''
                    if len(previous_word) == 1 and previous_word.isupper():
                        continue
                    if previous_word.casefold() in abbreviations:
                        continue
                sentence_end = boundary.end()
                sentences.append(text[sentence_start:sentence_end])
                whitespace = re.match('\\s+', text[sentence_end:])
                sentence_start = sentence_end + (len(whitespace.group(0)) if whitespace else 0)
            if text[sentence_start:].strip():
                sentences.append(text[sentence_start:])
            sentences = [s.strip() for s in sentences if s.strip()]
            if subset.caption_tag_dropout_rate > 0:
                sentences = [s for s in sentences if random.random() >= subset.caption_tag_dropout_rate]
            if subset.shuffle_caption:
                random.shuffle(sentences)
            return ' '.join(sentences)

        def shuffle_lists_and_paras_local(text):
            paras = text.split('\n\n')
            shuffled_paras = []
            for p in paras:
                p = p.strip()
                if not p:
                    continue
                if re.search('(?m)^(-\\s|\\d+\\.\\s)', p):
                    markers = list(re.finditer('(?m)^(-\\s|\\d+\\.\\s)', p))
                    items = []
                    preamble = p[:markers[0].start()].strip()
                    preamble = shuffle_sentences_local(preamble) if preamble else ''
                    for (i, match) in enumerate(markers):
                        start = match.start()
                        end = markers[i + 1].start() if i + 1 < len(markers) else len(p)
                        items.append(p[start:end].strip())
                    if subset.caption_tag_dropout_rate > 0:
                        items = [item for item in items if random.random() >= subset.caption_tag_dropout_rate]
                    if subset.shuffle_caption:
                        random.shuffle(items)
                    res = []
                    if preamble:
                        res.append(preamble)
                    res.extend(items)
                    if res:
                        shuffled_paras.append('\n'.join(res))
                else:
                    shuffled_p = shuffle_sentences_local(p)
                    if shuffled_p:
                        shuffled_paras.append(shuffled_p)
            if subset.shuffle_caption:
                random.shuffle(shuffled_paras)
            return '\n\n'.join(shuffled_paras)

        def shuffle_h2_local(text):
            h2_splits = list(re.finditer('(?m)^##\\s+[^\\n]+', text))
            if not h2_splits:
                return shuffle_lists_and_paras_local(text)
            preamble = text[:h2_splits[0].start()].strip()
            preamble = shuffle_lists_and_paras_local(preamble) if preamble else ''
            blocks = []
            for (i, match) in enumerate(h2_splits):
                start = match.start()
                end = h2_splits[i + 1].start() if i + 1 < len(h2_splits) else len(text)
                header = match.group(0)
                content = text[match.end():end].strip()
                shuffled_content = shuffle_lists_and_paras_local(content)
                blocks.append((header, shuffled_content))
            if subset.shuffle_caption:
                random.shuffle(blocks)
            res = []
            if preamble:
                res.append(preamble)
            for (h, c) in blocks:
                if c:
                    res.append(h)
                    res.append(c)
            return '\n'.join(res)

        def shuffle_markdown_local(text):
            h1_splits = list(re.finditer('(?m)^(?:\\d+\\.\\s*)?#\\s+(?:\\d+\\.)?[^\\n]+', text))
            if not h1_splits:
                return shuffle_h2_local(text)
            preamble = text[:h1_splits[0].start()].strip()
            preamble = shuffle_h2_local(preamble) if preamble else ''
            blocks = []
            for (i, match) in enumerate(h1_splits):
                start = match.start()
                end = h1_splits[i + 1].start() if i + 1 < len(h1_splits) else len(text)
                header = match.group(0)
                content = text[match.end():end].strip()
                shuffled_content = shuffle_h2_local(content)
                blocks.append((header, shuffled_content))
            if subset.shuffle_caption:
                random.shuffle(blocks)
            res = []
            if preamble:
                res.append(preamble)
            for (h, c) in blocks:
                if c:
                    res.append(h)
                    res.append(c)
            return '\n\n'.join(res)

        def shuffle_json_local(text):
            splits = list(re.finditer('(?m)^[\\w \\t_-]+:', text))
            if not splits:
                return shuffle_sentences_local(text)
            preamble = text[:splits[0].start()].strip()
            preamble = shuffle_sentences_local(preamble) if preamble else ''
            blocks = []
            for (i, match) in enumerate(splits):
                start = match.start()
                end = splits[i + 1].start() if i + 1 < len(splits) else len(text)
                key = match.group(0)
                val = text[match.end():end].strip()
                shuffled_val = shuffle_sentences_local(val)
                if shuffled_val:
                    blocks.append(f'{key} {shuffled_val}')
            if subset.shuffle_caption:
                random.shuffle(blocks)
            res = []
            if preamble:
                res.append(preamble)
            res.extend(blocks)
            return '\n'.join(res)
        filename = os.path.basename(absolute_path)
        if getattr(subset, 'caption_format', 'auto') == 'nlp':
            filename = 'caption_short.txt'
        elif getattr(subset, 'caption_format', 'auto') == 'tags':
            filename = 'caption.txt'
        name_no_ext = os.path.splitext(filename)[0]
        md_formats = NATURAL_LANGUAGE_CAPTION_MD_FORMATS
        json_formats = NATURAL_LANGUAGE_CAPTION_JSON_FORMATS
        text_formats = NATURAL_LANGUAGE_CAPTION_TEXT_FORMATS
        matched_format = None
        if is_merged_caption_text(caption):
            matched_format = '_merged_caption'
        else:
            for fmt in md_formats + json_formats + text_formats:
                if name_no_ext.endswith(fmt):
                    matched_format = fmt
                    break
        if matched_format == '_merged_caption':
            if getattr(subset, 'preserve_anatomy_labels_on_dropout', False):
                raise ValueError('preserve_anatomy_labels_on_dropout supports tag captions and extracted NLP tag blocks, not merged captions; use a tag-caption subset for anatomy dropout protection')
            caption = render_merged_caption_text(caption, subset.merged_caption_mode_weights, subset.merged_caption_section_dropout, subset.shuffle_caption, subset.caption_tag_dropout_rate, get_nlp_caption_filter_pattern(subset), artist_tag_format=artist_tag_format if subset.caption_tag_dropout_rate > 0 or any(rate > 0 for rate in parse_merged_caption_section_dropout(subset.merged_caption_section_dropout).values()) else None, **{'options': get_merged_caption_options(subset), 'diagnostics': getattr(self, '_caption_diagnostics', None)} if get_merged_caption_options(subset) is not None or getattr(self, '_caption_diagnostics', None) is not None else {})
            if caption:
                caption = caption_with_artist_affixes(caption, subset.caption_prefix, subset.caption_suffix, artist_tag_format)
            caption, merged_artist_names = extract_artist_conditioning_from_rendered_text(caption, artist_tag_format)
            merged_artist_names = [name for name in merged_artist_names if artist_dropout_rate <= 0 or random.random() >= artist_dropout_rate]
            if getattr(subset, 'enable_artist_conditioning_library', False):
                artist_conditioning_names = merged_artist_names
            elif merged_artist_names:
                caption = ', '.join(([caption] if caption else []) + [artist_tag_format.format(artist=name) for name in merged_artist_names])
        elif matched_format:
            if subset.enable_wildcard:
                replacer1 = '__SD_SCRIPTS_ESCAPED_OPEN_BRACE__'
                replacer2 = '__SD_SCRIPTS_ESCAPED_CLOSE_BRACE__'
                while replacer1 in caption or replacer2 in caption:
                    replacer1 += '_'
                    replacer2 += '_'
                caption = caption.replace('{{', replacer1).replace('}}', replacer2)

                def replace_wildcard(match):
                    return random.choice(match.group(1).split('|'))
                caption = re.sub('\\{([^}]+)\\}', replace_wildcard, caption)
                caption = caption.replace(replacer1, '{').replace(replacer2, '}')
            caption, nlp_artist_names = extract_artist_conditioning_from_rendered_text(caption, artist_tag_format)
            (desc, tags) = extract_tags_local(caption)
            if nlp_artist_names:
                tags = ', '.join(([tags] if tags else []) + [artist_tag_format.format(artist=name) for name in nlp_artist_names])
            desc = remove_null_nlp_caption_fields(desc, matched_format[1:])
            nlp_filter_pattern = get_nlp_caption_filter_pattern(subset)
            if nlp_filter_pattern is not None:
                desc = render_merged_nlp_section(desc, matched_format[1:], False, 0, nlp_filter_pattern)
            if matched_format in md_formats:
                desc = shuffle_markdown_local(desc)
            elif matched_format in json_formats:
                desc = shuffle_json_local(desc)
            elif matched_format in text_formats:
                if matched_format == '_short':
                    desc = shuffle_sentences_local(desc)
                else:
                    desc = shuffle_lists_and_paras_local(desc)
            caption = tags
        elif subset.enable_wildcard:
            if '\n' in caption:
                caption = random.choice(caption.split('\n'))
            replacer1 = '__SD_SCRIPTS_ESCAPED_OPEN_BRACE__'
            replacer2 = '__SD_SCRIPTS_ESCAPED_CLOSE_BRACE__'
            while replacer1 in caption or replacer2 in caption:
                replacer1 += '_'
                replacer2 += '_'
            caption = caption.replace('{{', replacer1).replace('}}', replacer2)

            def replace_wildcard(match):
                return random.choice(match.group(1).split('|'))
            caption = re.sub('\\{([^}]+)\\}', replace_wildcard, caption)
            caption = caption.replace(replacer1, '{').replace(replacer2, '}')
        else:
            caption = caption.split('\n')[0]
        if matched_format is None and any(match.group(1).lstrip().startswith(('.', '!', '?')) for match in artist_field_pattern(artist_tag_format).finditer(caption)):
            caption, embedded_artist_names = extract_artist_conditioning_from_rendered_text(caption, artist_tag_format)
            caption = ', '.join(([caption] if caption else []) + [artist_tag_format.format(artist=name) for name in embedded_artist_names])
        if matched_format != '_merged_caption' and (subset.shuffle_caption or subset.token_warmup_step > 0 or subset.caption_tag_dropout_rate > 0 or (artist_dropout_rate > 0) or getattr(subset, 'enable_artist_conditioning_library', False)):
            original_caption = caption
            fixed_tokens = []
            flex_tokens = []
            fixed_suffix_tokens = []
            if hasattr(subset, 'keep_tokens_separator') and subset.keep_tokens_separator and (subset.keep_tokens_separator in caption):
                (fixed_part, flex_part) = caption.split(subset.keep_tokens_separator, 1)
                if subset.keep_tokens_separator in flex_part:
                    (flex_part, fixed_suffix_part) = flex_part.split(subset.keep_tokens_separator, 1)
                    fixed_suffix_tokens = [t.strip() for t in fixed_suffix_part.split(subset.caption_separator) if t.strip()]
                fixed_tokens = [t.strip() for t in fixed_part.split(subset.caption_separator) if t.strip()]
                flex_tokens = [t.strip() for t in flex_part.split(subset.caption_separator) if t.strip()]
            else:
                tokens = [token for token in (t.strip() for t in caption.strip().split(subset.caption_separator)) if token]
                flex_tokens = tokens[:]
                if subset.keep_tokens > 0:
                    fixed_tokens = flex_tokens[:subset.keep_tokens]
                    flex_tokens = tokens[subset.keep_tokens:]
            if subset.token_warmup_step < 1:
                subset.token_warmup_step = math.floor(subset.token_warmup_step * self.max_train_steps)
            if subset.token_warmup_step and self.current_step < subset.token_warmup_step:
                tokens_len = math.floor(self.current_step * ((len(flex_tokens) - subset.token_warmup_min) / subset.token_warmup_step)) + subset.token_warmup_min
                flex_tokens = flex_tokens[:tokens_len]
            if not hasattr(self, '_protected_tags'):
                self._protected_tags = set()
                if hasattr(self, 'protected_tags_file') and self.protected_tags_file and os.path.exists(self.protected_tags_file):
                    logger.info(f'Loading protected tags from {self.protected_tags_file}')
                    with open(self.protected_tags_file, 'r', encoding='utf-8') as f:
                        self._protected_tags = {line.strip().lower() for line in f if line.strip()}
                    logger.info(f'Loaded {len(self._protected_tags)} protected tags.')
            log_tag_dropout = self.log_caption_tag_dropout and (subset.caption_tag_dropout_rate > 0 or artist_dropout_rate > 0)

            def dropout_artist_tags(tokens, record_details=False):
                if artist_dropout_rate <= 0:
                    return (tokens, [])
                kept = []
                dropped_tokens = []
                for token in tokens:
                    is_artist_tag = is_artist_style_tag(token, artist_tag_format)
                    if is_artist_tag and random.random() < artist_dropout_rate:
                        if record_details:
                            dropped_tokens.append(token)
                    else:
                        kept.append(token)
                return (kept, dropped_tokens)

            def dropout_tags(tokens, record_details=False):
                if subset.caption_tag_dropout_rate <= 0:
                    return (tokens, [], [])
                kept = []
                protected_tokens = []
                dropped_tokens = []
                for token in tokens:
                    normalized_token = token.strip().casefold()
                    is_protected = normalized_token in self._protected_tags
                    if is_artist_style_tag(token, artist_tag_format):
                        is_protected = True
                    if is_protected or random.random() >= subset.caption_tag_dropout_rate:
                        kept.append(token)
                        if record_details and is_protected:
                            protected_tokens.append(token)
                    elif record_details:
                        dropped_tokens.append(token)
                return (kept, protected_tokens, dropped_tokens)
            if subset.shuffle_caption:
                random.shuffle(flex_tokens)
            before_dropout_tokens = fixed_tokens + flex_tokens + fixed_suffix_tokens
            (fixed_tokens, fixed_artist_drops) = dropout_artist_tags(fixed_tokens, log_tag_dropout)
            (flex_tokens, flex_artist_drops) = dropout_artist_tags(flex_tokens, log_tag_dropout)
            (fixed_suffix_tokens, fixed_suffix_artist_drops) = dropout_artist_tags(fixed_suffix_tokens, log_tag_dropout)
            artist_dropped_tokens = fixed_artist_drops + flex_artist_drops + fixed_suffix_artist_drops
            (flex_tokens, protected_tokens, dropped_tokens) = dropout_tags(flex_tokens, log_tag_dropout)
            after_dropout_tokens = fixed_tokens + flex_tokens + fixed_suffix_tokens
            final_tokens = after_dropout_tokens
            if getattr(subset, 'preserve_anatomy_labels_on_dropout', False):
                final_tokens = restore_anatomy_labels_after_dropout(before_dropout_tokens, after_dropout_tokens, getattr(subset, 'anatomy_specific_tags', None))
            if getattr(subset, 'enable_artist_conditioning_library', False):
                (final_tokens, artist_conditioning_names) = partition_artist_conditioning_tags(final_tokens, artist_tag_format)
            if log_tag_dropout:
                logger.info('Caption tag dropout details:')
                logger.info(f'  Original caption: "{original_caption}"')
                logger.info(f'  Tokens before dropout: {before_dropout_tokens}')
                logger.info(f'  Protected tokens kept: {protected_tokens}')
                logger.info(f'  Artist tags dropped: {artist_dropped_tokens}')
                logger.info(f'  Other tags dropped: {dropped_tokens}')
                logger.info(f'  Tokens after dropout (before anatomy protection): {after_dropout_tokens}')
                logger.info(f'  Final tokens: {final_tokens}')
                if artist_conditioning_names:
                    logger.info(f'  Artist-library lookups: {artist_conditioning_names}')
            caption = ', '.join(final_tokens)
        if matched_format and matched_format != '_merged_caption':
            total_len = len(desc) + len(caption)
            if total_len > 2500 and getattr(subset, 'move_tags_to_front_for_long_captions', False):
                desc = re.sub('\\n{3,}', '\n\n', desc).strip()
                caption = caption + '\n' + desc if caption else desc
            else:
                desc = re.sub('\\n{3,}', '\n\n', desc).strip()
                if matched_format in json_formats:
                    caption = desc + '\n' + caption if caption else desc
                else:
                    caption = desc + (' ' + caption if caption else '')
        if subset.secondary_separator:
            caption = caption.replace(subset.secondary_separator, subset.caption_separator)
        for (str_from, str_to) in self.replacements.items():
            if str_from == '':
                if type(str_to) == list:
                    caption = random.choice(str_to)
                else:
                    caption = str_to
            else:
                caption = caption.replace(str_from, str_to)
    if is_merged_caption_input:
        caption = caption_with_newline_spaces(caption)
    if return_artist_conditioning:
        return (caption, artist_conditioning_names)
    return caption


def add_dataset_caption_arguments(parser):
    from dataclasses import fields
    from library.config_util import BaseSubsetParams
    for field in fields(BaseSubsetParams):
        flag = "--" + field.name
        if flag in parser._option_string_actions:
            continue
        default = field.default
        if isinstance(default, bool):
            parser.add_argument(flag, action="store_true", default=default)
        elif isinstance(default, (str, int, float)):
            parser.add_argument(flag, type=type(default), default=default)
    if "--artist_tag_dropout_rate" not in parser._option_string_actions:
        parser.add_argument("--artist_tag_dropout_rate", type=float, default=None,
                            help="Artist-only dropout; defaults to each subset's caption_tag_dropout_rate")
    if "--natural_language_caption_loss_weight" not in parser._option_string_actions:
        parser.add_argument("--natural_language_caption_loss_weight", type=float, default=1.0)


def normalize_remove_filter(remove_filter: Optional[Union[dict, List[dict]]]) -> List[dict]:
    if not remove_filter:
        return []
    rules = [remove_filter] if isinstance(remove_filter, dict) else list(remove_filter)
    normalized = []
    for (i, rule) in enumerate(rules):
        if not isinstance(rule, dict):
            raise ValueError(f'remove_filter entry #{i} must be a table/dict')
        contains = rule.get('contains', rule.get('substrings', rule.get('strings')))
        if isinstance(contains, str):
            contains = [contains]
        if not contains or not all((isinstance(s, str) and s for s in contains)):
            raise ValueError(f'remove_filter entry #{i} must have contains = ["text", ...]')
        rate = _parse_remove_filter_rate(rule.get('rate', rule.get('remove_rate', 1.0)))
        normalized.append({'contains': list(contains), 'rate': rate, 'case_sensitive': bool(rule.get('case_sensitive', False))})
    return normalized


def _parse_remove_filter_rate(rate) -> float:
    if isinstance(rate, str):
        rate = rate.strip()
        if rate.endswith('%'):
            rate = float(rate[:-1].strip()) / 100.0
        else:
            rate = float(rate)
    elif isinstance(rate, (int, float)) and rate > 1:
        rate = rate / 100.0
    else:
        rate = float(rate)
    if rate < 0.0 or rate > 1.0:
        raise ValueError(f"remove_filter rate must be between 0 and 1, or a percent string such as '20%': {rate}")
    return rate
