-- How much work does each blocking rule save, and how many true matches does it
-- keep? Ground truth is used here only to judge the rules, never to build pairs.
WITH all_pairs AS (
    SELECT la.canonical_room_id = lb.canonical_room_id  AS is_match,
           COALESCE(c.same_type, FALSE)                 AS same_type,
           COALESCE(c.similar_size, FALSE)              AS similar_size
    FROM clean a
    JOIN clean b
      ON a.hotel_id = b.hotel_id AND a.supplier <> b.supplier AND a.listing_id < b.listing_id
    JOIN labels la ON la.listing_id = a.listing_id
    JOIN labels lb ON lb.listing_id = b.listing_id
    LEFT JOIN candidate_pairs c ON c.listing_a = a.listing_id AND c.listing_b = b.listing_id
),
rules AS (
    SELECT 1 AS step, 'Same hotel only' AS blocking_rule, is_match, TRUE AS kept FROM all_pairs
    UNION ALL SELECT 2, 'Same room type', is_match, same_type FROM all_pairs
    UNION ALL SELECT 3, 'Similar size', is_match, similar_size FROM all_pairs
    UNION ALL SELECT 4, 'Same type or similar size', is_match, same_type OR similar_size
              FROM all_pairs
)
SELECT
    blocking_rule,
    COUNT(*) FILTER (kept)                                                     AS pairs,
    COUNT(*) FILTER (kept AND is_match)                                        AS true_matches,
    ROUND(100.0 * COUNT(*) FILTER (kept AND is_match)
          / COUNT(*) FILTER (is_match), 1)                                     AS matches_kept_pct,
    ROUND(100.0 * COUNT(*) FILTER (NOT kept) / COUNT(*), 1)                    AS pairs_removed_pct,
    ROUND(100.0 * COUNT(*) FILTER (kept AND is_match) / COUNT(*) FILTER (kept), 1)
                                                                               AS match_share_pct
FROM rules
GROUP BY step, blocking_rule
ORDER BY step;
