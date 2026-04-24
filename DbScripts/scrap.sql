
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
SELECT vocabularyId, value from Vocabulary where value  = "resistor" order by vocabularyId;

SELECT table_schema "TextTokenizer",
        ROUND(SUM(data_length + index_length) / 1024 / 1024, 1) "DB Size in MB"
FROM information_schema.tables
GROUP BY table_schema;
select *from Book where bookid in (select bookid from Token where bookId > 1 group by bookid);

select count(*), max(vocabularyId) from Vocabulary;
delete from Vocabulary where vocabularyId =  99999999;
insert into Vocabulary(vocabularyId, value)
values(16581376, '<EOF>');

select * from Vocabulary where value = 'Hello,';
 select * from Token limit  100;
SELECT 
    table_name AS `Table`, 
    round(((data_length + index_length) / 1024 / 1024), 2) `Size in MB` 
FROM information_schema.TABLES 
WHERE table_schema = "TextTokenizer";


	select 
        vocabId
	from Token
    where bookId = 2
    group by vocabId;

select 
	count(*) as wordCount
from (
	select wordOrder, vocabId, bookId FROM Token where bookId = 4 and vocabId = 4454042 group by wordOrder, vocabId, bookId
) as bookVocabOrder;


select 
	count(*) as wordCount
from (
	select wordOrder, vocabId, bookId FROM Token group by wordOrder, vocabId, bookId
) as bookVocabOrder where bookId = 4 and vocabId = 13506201 ;


	select
		t.vocabId,
		v.value
	from Token t
    join Vocabulary v ON v.vocabularyId = t.vocabId
    where t.bookId = 1
    group by v.value, t.vocabId;



