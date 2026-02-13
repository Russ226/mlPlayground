
select count(*)from Token;
select count(*) from Morpheme;
select * from Token order by TokenID desc;
select * from Token where bookId > 4;
select *from Book;
select *from Author;
select * from Morpheme;
Select * from Morpheme where value = "tr";
SELECT vocabularyId, value from Vocabulary;

SELECT table_schema "TextTokenizer",
        ROUND(SUM(data_length + index_length) / 1024 / 1024, 1) "DB Size in MB"
FROM information_schema.tables
GROUP BY table_schema;