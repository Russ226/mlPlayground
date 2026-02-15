
select count(*)from Token;
select count(*) from Morpheme;
SELECT  count(*) from Vocabulary;
select * from Token order by TokenID desc;
select bookid from Token where bookId > 1 group by bookid;
select *from Book;
select *from Author;
select * from Morpheme;
Select * from Morpheme where MorphemeId = 3372980;
Select * from Morpheme where value = "fo";
SELECT vocabularyId, value from Vocabulary where value  = "UKRAINIAN" order by vocabularyId;

SELECT table_schema "TextTokenizer",
        ROUND(SUM(data_length + index_length) / 1024 / 1024, 1) "DB Size in MB"
FROM information_schema.tables
GROUP BY table_schema;
select *from Book where bookid in (select bookid from Token where bookId > 1 group by bookid);



SELECT 
    table_name AS `Table`, 
    round(((data_length + index_length) / 1024 / 1024), 2) `Size in MB` 
FROM information_schema.TABLES 
WHERE table_schema = "TextTokenizer";

delete from Token where bookId in (1,2)