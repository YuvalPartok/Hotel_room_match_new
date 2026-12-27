-- What happened to each field after comparing it with the description?
SELECT
    field,
    COUNT(*) FILTER (status = 'agree')                AS agree,
    COUNT(*) FILTER (status = 'conflict')             AS conflict,
    COUNT(*) FILTER (status = 'field only')           AS field_only,
    COUNT(*) FILTER (status = 'filled from text')     AS filled_from_text,
    COUNT(*) FILTER (status = 'impossible, replaced') AS impossible_replaced,
    COUNT(*) FILTER (status = 'impossible, removed')  AS impossible_removed,
    COUNT(*) FILTER (status = 'missing')              AS missing
FROM comparison
GROUP BY field
ORDER BY conflict DESC, field;
