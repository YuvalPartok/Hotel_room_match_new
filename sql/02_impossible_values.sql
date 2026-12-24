-- Which rules are broken, and by which supplier?
SELECT field, problem, supplier, COUNT(*) AS listings
FROM impossible_values
GROUP BY field, problem, supplier
ORDER BY field, problem, supplier;
